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
    let (kind, us) = if aug.is_some() {
        ("US", "T")
    } else {
        ("NC", "F")
    };
    let chi = |l: i32, a: f64| {
        array(
            &r.iter()
                .map(|r| r.powi(l + 1) * (-a * r * r).exp())
                .collect::<Vec<_>>(),
        )
    };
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
    assert!(
        charge <= 1e-12 * electrons.max(1.),
        "{label}: charge {charge:e}"
    );
    assert!(
        u.augmentation_charge.abs() > 1e-3,
        "{label}: augmentation inactive"
    );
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
    // k lists on the skewed and slab cells: the synthetic NC set itself
    // (hence also Q = 0) does not converge with fixed occupations in the fcc
    // cell and at Gamma at these tiny cutoffs (charge sloshing / XC
    // screening budget on the NC path alone), so those carry no Q = 0
    // information.
    for (name, cell, atoms) in cells().into_iter().skip(1) {
        {
            let (kname, points) = ("k", klist());
            let o = ScfOptions {
                density_cutoff_hartree: None,
                cutoff_hartree: if name == "slab" { 2.0 } else { 1.5 },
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
            // Owner decision A (2026-12-01): no end-of-SCF eigenvalue gate.
            // The two SCFs take different paths (kept H X on for NC, off for
            // USPP) and stop independently at dr2 ~ 3e-13 Ry; eigenvalues are
            // first order in the residual density error (|dn| ~ sqrt(1e-12)),
            // the energy second order. Measured: 1.47e-8 Ha (skewed k list).
            // The eigenpair identity is checked at equal potential below.
            equal_potential_eigenpairs(name, &cell, &atoms, &o, &points, &n, &u, br);
        }
    }
}

/// Equal-potential check (owner decision A): from the converged NC density,
/// the NC complex operator and the USPP(Q = 0) generalized operator on the
/// same potential, basis, grid and start; occupied eigenvalues and
/// eigenvectors must agree (bitwise expected: S X = X exactly at Q = 0).
#[allow(clippy::too_many_arguments)]
fn equal_potential_eigenpairs(
    name: &str,
    cell: &Cell,
    atoms: &[Atom],
    o: &ScfOptions,
    points: &[KPoint],
    nc_pp: &Pseudopotential,
    us_pp: &Pseudopotential,
    nc: &dft_engine::ScfResult,
) {
    use dft_basis::FftGridSpec;
    use dft_physics::{
        distributed_complex::DistributedComplexHamiltonian,
        hamiltonian::{NonlocalOperator, Species},
        uspp::DistributedGeneralizedComplexHamiltonian,
    };
    use dft_solvers::{ref_davidson, ref_davidson_complex, ref_davidson_generalized};
    let comm = serial();
    // The fixed-density start requires four empty bands.
    let o = &ScfOptions {
        bands: Some(8),
        ..o.clone()
    };
    let (state, potentials) = dft_engine::refstart::start_kpoints_from_density(
        StartInput {
            cell,
            atoms,
            potentials: &[SpeciesPotential {
                label: "Xx",
                potential: nc_pp,
            }],
            options: o,
        },
        std::slice::from_ref(&nc.density),
        points,
        &comm,
    )
    .unwrap();
    let full = state.fields.gather(&comm, &potentials[0]).unwrap();
    let full = full.as_slice().unwrap();
    let dims = state.grid.dims();
    let v0 = full.iter().sum::<f64>() / full.len() as f64;
    let mut positions = Vec::new();
    for a in atoms {
        positions.push(
            cell.fractional_to_cartesian_bohr(a.fractional_position.map(|r| r.rem_euclid(1.))),
        );
    }
    let db =
        dft_basis::PlaneWaveBasis::new(cell, dft_units::Hartree(4. * o.cutoff_hartree)).unwrap();
    let mut worst: (f64, f64) = (0., 0.);
    for (k, block) in state.blocks.iter().enumerate() {
        let basis = &block.basis;
        let grid = FftGridSpec::new(basis, &db, Some(dims)).unwrap();
        let nl = |pp: &Pseudopotential| {
            NonlocalOperator::new(
                basis,
                cell.volume_bohr3(),
                &[Species {
                    potential: pp,
                    positions_bohr: &positions,
                }],
            )
            .unwrap()
        };
        let (nl_nc, nl_us) = (nl(nc_pp), nl(us_pp));
        let bands = state.orbitals.0[k].cols();
        let cap = (2 * bands).min(basis.vectors().len());
        let pool = dft_numerics::pool::WorkerPool::new(1).unwrap();
        let mut a =
            DistributedComplexHamiltonian::new_owned(basis, &grid, &nl_nc, cap, 0, 1, pool.clone())
                .unwrap();
        let q: Vec<Vec<f64>> = nl_us
            .atoms()
            .iter()
            .map(|x| vec![0.; x.channel_count() * x.channel_count()])
            .collect();
        let mut b = DistributedGeneralizedComplexHamiltonian::new_owned(
            &comm, basis, &grid, &nl_us, None, q, cap, pool,
        )
        .unwrap();
        let va: Vec<f64> = a.plane_offsets().iter().map(|&i| full[i]).collect();
        let vb: Vec<f64> = b.plane_offsets().iter().map(|&i| full[i]).collect();
        assert_eq!(va, vb);
        a.set_owned_potential(&va, 1).unwrap();
        b.set_owned_potential(&vb, 1).unwrap();
        let ha: Vec<f64> = a.diagonal_static().iter().map(|d| d + v0).collect();
        let hb: Vec<f64> = b.diagonal_static().iter().map(|d| d + v0).collect();
        let start = &state.orbitals.0[k];
        let mut options = ref_davidson::Options::new(bands, 1e-11, 4);
        options.max_iterations = 60;
        let sa = ref_davidson_complex::solve(&comm, &mut a, start, &ha, options).unwrap();
        let sdiag = b.s_diag().to_vec();
        let sb =
            ref_davidson_generalized::solve(&comm, &mut b, start, &hb, &sdiag, options).unwrap();
        let de = sa.eigenvalues[..4]
            .iter()
            .zip(&sb.eigenvalues[..4])
            .map(|(x, y)| (x - y).abs())
            .fold(0., f64::max);
        // Occupied subspace: || X_a - X_b (X_b^H X_a) || over the 4 bands.
        let (xa, xb) = (&sa.eigenvectors, &sb.eigenvectors);
        let rows = xa.rows();
        let mut dsub: f64 = 0.;
        for j in 0..4 {
            let coeffs: Vec<_> = (0..4)
                .map(|i| {
                    (0..rows)
                        .map(|r| xb[(r, i)].conj() * xa[(r, j)])
                        .sum::<dft_physics::data::Complex64>()
                })
                .collect();
            for r in 0..rows {
                let proj: dft_physics::data::Complex64 =
                    (0..4).map(|i| xb[(r, i)] * coeffs[i]).sum();
                dsub = dsub.max((xa[(r, j)] - proj).norm());
            }
        }
        let bitwise = sa
            .eigenvalues
            .iter()
            .zip(&sb.eigenvalues)
            .all(|(x, y)| x.to_bits() == y.to_bits())
            && xa == xb;
        println!(
            "S2c Q=0 equal potential {name} k{k}: max |d eps_occ| = {de:.2e}, occupied subspace defect {dsub:.2e}, bitwise {bitwise}"
        );
        worst = (worst.0.max(de), worst.1.max(dsub));
    }
    assert!(worst.0 <= 1e-12 && worst.1 <= 1e-12, "{name}: {worst:?}");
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
        let one = run_k(
            &cell,
            &atoms,
            &potentials,
            &single,
            &klist(),
            tight,
            &serial(),
        )
        .unwrap();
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
    let base = run_k(
        &cell,
        &atoms,
        &potentials,
        &o,
        &klist(),
        Profile::default(),
        &serial(),
    )
    .unwrap();
    let e0 = check(&base, 8., &format!("{name} serial"));
    let threaded = ScfOptions {
        threads: 2,
        ..o.clone()
    };
    let t = run_k(
        &cell,
        &atoms,
        &potentials,
        &threaded,
        &klist(),
        Profile::default(),
        &serial(),
    )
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
            let r = run_k(
                &cell,
                &atoms,
                &potentials,
                &o,
                &klist(),
                Profile::default(),
                comm,
            )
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
        assert!(
            out.iter()
                .all(|r| r.0 && r.1.to_bits() == out[0].1.to_bits())
        );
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
    // The strict oracle path rejects USPP by name.
    let m = message(ScfOptions {
        cutoff_hartree: 1.5,
        bands: Some(6),
        ..strict
    });
    println!("S2c rejection: {m}");
    assert!(m.contains("standard"), "{m}");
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
    // USPP-S3 lifts the spin rejection (collinear USPP/PAW: tests/paw_scf.rs).
    // USPP-S4a/S4b: the force and stress rows are available.
    let ledger = dft_engine::forces::derivative_ledger_with_uspp(true);
    assert!(dft_engine::forces::require_complete(&ledger).is_ok());
    assert!(
        ledger
            .iter()
            .filter(|e| e.term_id.starts_with("uspp_"))
            .all(|e| e.force_available && e.stress_available)
    );
    assert!(
        dft_engine::forces::require_complete(&dft_engine::forces::derivative_ledger_with_uspp(
            false
        ))
        .is_ok()
    );
}

/// USPP-QIJ diagnostic switch `USPP_QIJ_SOURCE`: the default `integral` keeps
/// `q = int Q^0 dr` and unit transform scales; `stored` puts `PP_Q` into the
/// overlap `q` and scales the `L = 0` transforms by `PP_Q / int Q^0` (same-l
/// pairs only), so `Omega Q_ab(0)` equals the overlap `q` under both values.
#[test]
fn qij_source_switch_default_integral_and_stored_consistent() {
    use dft_physics::uspp::{UsppSpeciesTables, qij_monopole_scales};
    let pp = uspp(4., 1.0);
    let aug = pp.augmentation().unwrap();
    let np = pp.projectors().len();
    let ls: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
    let integral = |i: usize, j: usize| {
        pp.augmentation_transform(i.min(j), i.max(j), 0, 0.)
            .unwrap()
            / (4. * PI)
    };
    let default = UsppSpeciesTables::from_pseudopotential(&pp).unwrap();
    assert!(qij_monopole_scales(&pp).unwrap().iter().all(|&s| s == 1.));
    let config =
        dft_numerics::switches::RunConfig::from_pairs(&[("uspp_qij_source", "stored")]).unwrap();
    let _scope = config.enter();
    let stored = UsppSpeciesTables::from_pseudopotential(&pp).unwrap();
    let scales = qij_monopole_scales(&pp).unwrap();
    for i in 0..np {
        for j in 0..np {
            let k = i * np + j;
            if ls[i] != ls[j] {
                assert_eq!(default.q_radial[k], 0.);
                assert_eq!(stored.q_radial[k], 0.);
                assert_eq!(scales[k], 1.);
                continue;
            }
            assert_eq!(default.q_radial[k], integral(i, j));
            assert_eq!(stored.q_radial[k], aug.q_integrals[k]);
            // Omega Q_ab(0) of the scaled table equals the overlap q.
            assert!((integral(i, j) * scales[k] - aug.q_integrals[k]).abs() <= 1e-15);
        }
    }
}

/// USPP-QIJ audit (diagnostic, ignored): for every UPF in the colon-separated
/// `USPP_QIJ_AUDIT_UPF` print per same-l pair the stored `PP_Q`, BAANDI's
/// `int Q_ij^0 dr` and their difference. Not BAANDI_* (test-only variable).
/// `USPP_QIJ_AUDIT_UPF=a.UPF:b.UPF cargo test -p dft-engine --test uspp_scf
/// qij_audit -- --ignored --nocapture`.
#[test]
#[ignore = "needs real UPF files given by USPP_QIJ_AUDIT_UPF"]
fn qij_audit() {
    let Ok(list) = std::env::var("USPP_QIJ_AUDIT_UPF") else {
        return;
    };
    for path in list.split(':').filter(|p| !p.is_empty()) {
        let pp = dft_upf::from_file_any_class(path).unwrap();
        let aug = pp.augmentation().unwrap();
        let ls: Vec<usize> = pp.projectors().iter().map(|p| p.l()).collect();
        let np = ls.len();
        println!(
            "== {path} np={np} l={ls:?} max_defect={:.3e}",
            aug.max_q_integral_defect
        );
        println!("pair l stored_q int_Q0 stored-int");
        for i in 0..np {
            for j in i..np {
                if ls[i] != ls[j] {
                    continue;
                }
                let int = pp.augmentation_transform(i, j, 0, 0.).unwrap() / (4. * PI);
                let st = aug.q_integrals[i * np + j];
                println!(
                    "{},{} {} {st:.14e} {int:.14e} {:+.4e}",
                    i + 1,
                    j + 1,
                    ls[i],
                    st - int
                );
            }
        }
    }
}

/// START-COMPLETENESS-227 trace (diagnostic, `#[ignore]`): the several-cell
/// runs with the start switch off and on, at the test's 6 bands and at 12
/// bands (reference for missed states). Prints the outcome, energy, maps and
/// the lowest Gamma eigenvalues of every arm.
#[test]
#[ignore = "diagnostic: START-COMPLETENESS-227 trace, run in release with --ignored --nocapture"]
fn start_random_trace_several_cells() {
    use dft_numerics::switches::RunConfig;
    let pp = uspp(4., 1.0);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    for (name, cell, atoms) in cells() {
        for (kname, points) in [("gamma", gamma()), ("k", klist())] {
            for bands in [6usize, 12] {
                for switch in ["off", "on"] {
                    let _g = RunConfig::from_pairs(&[("refscf_start_random", switch)])
                        .unwrap()
                        .enter();
                    let o = if name == "slab" {
                        ScfOptions {
                            cutoff_hartree: 2.0,
                            density_cutoff_hartree: Some(16.0),

                            ..options(bands)
                        }
                    } else {
                        options(bands)
                    };
                    match run_k(
                        &cell,
                        &atoms,
                        &potentials,
                        &o,
                        &points,
                        Profile::default(),
                        &serial(),
                    ) {
                        Ok(run) => {
                            let r = &run.outcome.result;
                            let g = r
                                .k_points
                                .iter()
                                .find(|k| k.point.fractional == [0.; 3])
                                .map(|k| {
                                    k.solution
                                        .eigenvalues
                                        .iter()
                                        .take(6)
                                        .map(|e| format!("{e:.6}"))
                                        .collect::<Vec<_>>()
                                        .join(" ")
                                })
                                .unwrap_or_default();
                            println!(
                                "[trace uspp] {name} {kname} bands {bands} switch {switch}: converged {}, E {:.12} Ha, maps {}, exit {}; Gamma eps {g}",
                                run.outcome.converged,
                                r.total_hartree(),
                                run.records.len(),
                                run.exit_reason
                            );
                        }
                        Err(e) => println!(
                            "[trace uspp] {name} {kname} bands {bands} switch {switch}: ERROR {e}"
                        ),
                    }
                }
            }
        }
    }
}

/// START-COMPLETENESS-227 trace 2 (diagnostic, `#[ignore]`): the Q = 0 and
/// NC runs of `q_zero_dataset_reproduces_the_norm_conserving_scf` (skewed and
/// slab cells, k list, tight threshold) at 6 and 12 bands, switch off and on.
#[test]
#[ignore = "diagnostic: START-COMPLETENESS-227 trace, run in release with --ignored --nocapture"]
fn start_random_trace_q_zero() {
    use dft_numerics::switches::RunConfig;
    let (u, n) = (uspp(4., 0.), nc(4.));
    let tight = Profile {
        threshold_ry: 1e-12,
        ..Profile::default()
    };
    for (name, cell, atoms) in cells().into_iter().skip(1) {
        for (label, pp) in [("Q=0", &u), ("NC", &n)] {
            for bands in [6usize, 12] {
                for switch in ["off", "on"] {
                    let _g = RunConfig::from_pairs(&[("refscf_start_random", switch)])
                        .unwrap()
                        .enter();
                    let o = ScfOptions {
                        density_cutoff_hartree: None,
                        cutoff_hartree: if name == "slab" { 2.0 } else { 1.5 },
                        ..options(bands)
                    };
                    let run = run_k(
                        &cell,
                        &atoms,
                        &[SpeciesPotential {
                            label: "Xx",
                            potential: pp,
                        }],
                        &o,
                        &klist(),
                        tight,
                        &serial(),
                    );
                    match run {
                        Ok(run) => {
                            let r = &run.outcome.result;
                            let g = r.k_points[0]
                                .solution
                                .eigenvalues
                                .iter()
                                .take(6)
                                .map(|e| format!("{e:.6}"))
                                .collect::<Vec<_>>()
                                .join(" ");
                            println!(
                                "[trace q0] {name} {label} bands {bands} switch {switch}: converged {}, E {:.12} Ha, maps {}; first k eps {g}",
                                run.outcome.converged,
                                r.total_hartree(),
                                run.records.len()
                            );
                        }
                        Err(e) => println!(
                            "[trace q0] {name} {label} bands {bands} switch {switch}: ERROR {}",
                            format!("{e}").chars().take(140).collect::<String>()
                        ),
                    }
                }
            }
        }
    }
}
