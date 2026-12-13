//! USPP-S3 PAW one-centre gates (design 11.3, ticket USPP-S3), on a synthetic
//! analytic PAW dataset built here (the same definitions as the independent
//! oracle `scripts/oracles/paw_one_center.py`). Real PSlibrary/PseudoDojo
//! datasets are exercised by the ignored `real_upf_*` test on dev08.
use dft_physics::paw::hartree::{multipole_energy, multipole_potential};
use dft_physics::paw::{
    AngularGrid, LebedevOrder, PawOneCenter, PawOneCenterResult, PawSphere, PawXc,
    SphereAugmentation, log_mesh,
};
use std::f64::consts::PI;

// ----------------------------------------------------------- synthetic data
const R_SPHERE: f64 = 2.0;
const CHANNEL_L: [usize; 4] = [0, 0, 1, 2];
const AE_ALPHA: [f64; 4] = [1.0, 0.6, 0.8, 0.7];
const AE_C: [f64; 4] = [0.3, -0.5, 0.2, 0.1];
const PS_P: [f64; 4] = [0.9, 0.5, 0.8, 0.6];
const PS_S: [f64; 4] = [-0.1, 0.05, -0.08, 0.04];
const PS_BETA: [f64; 4] = [1.2, 0.9, 1.1, 1.0];
const Q_GAMMA: f64 = 2.0;
const AE_CORE: (f64, f64) = (8.0, 6.0);
const PS_CORE: (f64, f64) = (0.6, 1.0);

fn q_amp(a: usize, b: usize, l: usize) -> f64 {
    0.05 * (1.0 + 0.3 * (a + b) as f64 - 0.2 * l as f64) * if (a + b) % 2 == 1 { -1.0 } else { 1.0 }
}

/// Dataset with radial channels `ls` on a log mesh ending at `R_SPHERE`.
fn sphere(ls: &[usize], dx: f64, n: usize) -> PawSphere {
    let (r, rab) = log_mesh(R_SPHERE, dx, n);
    let wave = |a: usize, ae: bool| -> Vec<f64> {
        let l = ls[a] as i32;
        r.iter()
            .map(|&r| {
                if ae {
                    r.powi(l + 1) * (1.0 + AE_C[a] * r) * (-AE_ALPHA[a] * r * r).exp()
                } else {
                    r.powi(l + 1) * (PS_P[a] + PS_S[a] * r * r) * (-PS_BETA[a] * r * r).exp()
                }
            })
            .collect()
    };
    let mut aug = Vec::new();
    for a in 0..ls.len() {
        for b in a..ls.len() {
            for l in (ls[a].abs_diff(ls[b])..=ls[a] + ls[b]).step_by(2) {
                aug.push(SphereAugmentation {
                    i: a,
                    j: b,
                    l,
                    values: r
                        .iter()
                        .map(|&r| q_amp(a, b, l) * r.powi(l as i32 + 2) * (-Q_GAMMA * r * r).exp())
                        .collect(),
                });
            }
        }
    }
    PawSphere {
        ae_wfc: (0..ls.len()).map(|a| wave(a, true)).collect(),
        ps_wfc: (0..ls.len()).map(|a| wave(a, false)).collect(),
        l: ls.to_vec(),
        aug,
        ae_core: r
            .iter()
            .map(|&r| AE_CORE.0 * (-AE_CORE.1 * r * r).exp())
            .collect(),
        ps_core: r
            .iter()
            .map(|&r| PS_CORE.0 * (-PS_CORE.1 * r * r).exp())
            .collect(),
        r,
        rab,
    }
}

/// Symmetric positive definite occupancy (mirrors `rho_matrix` of the oracle).
fn rho_matrix(nb: usize, spin: usize) -> Vec<f64> {
    let (phase, diag, scale) = [(0.0, 0.2, 0.3), (0.4, 0.15, 0.2), (1.1, 0.1, 0.15)][spin];
    let b = |i: usize, k: usize| (1.0 + phase + 0.7 * i as f64 + 1.3 * k as f64).sin();
    let mut m = vec![0.0; nb * nb];
    for i in 0..nb {
        for j in 0..nb {
            let s: f64 = (0..nb).map(|k| b(i, k) * b(j, k)).sum();
            m[i * nb + j] = if i == j { diag } else { 0.0 } + scale * s / nb as f64;
        }
    }
    m
}

fn direction(nb: usize, seed: f64) -> Vec<f64> {
    let mut m = vec![0.0; nb * nb];
    for i in 0..nb {
        for j in 0..nb {
            let f = |a: usize, b: usize| (seed + 0.9 * a as f64 + 0.4 * b as f64).cos();
            m[i * nb + j] = 0.05 * (f(i, j) + f(j, i));
        }
    }
    m
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn eval(oc: &PawOneCenter, rho: &[Vec<f64>]) -> PawOneCenterResult {
    oc.evaluate(rho).expect("one-centre evaluation")
}

// ---------------------------------------------------- radial Poisson gate
/// `int_0^r t^(2k) exp(-a t^2) dt`.
fn gauss_moment(k: usize, a: f64, r: f64) -> f64 {
    let x = a * r * r;
    if x <= 4.0 {
        // sum_n (-a)^n r^(2k+2n+1) / (n! (2k+2n+1))
        let mut term = r.powi(2 * k as i32 + 1);
        let mut sum = 0.0;
        for n in 0..200 {
            let t = term / (2 * k + 2 * n + 1) as f64;
            sum += t;
            if t.abs() < 1e-18 * sum.abs() {
                break;
            }
            term *= -x / (n + 1) as f64;
        }
        sum
    } else {
        let mut j = 0.5 * (PI / a).sqrt() * libm::erf(a.sqrt() * r);
        for kk in 1..=k {
            j = ((2 * kk - 1) as f64 * j - r.powi(2 * kk as i32 - 1) * (-x).exp()) / (2.0 * a);
        }
        j
    }
}

#[test]
fn paw_onecentre_poisson_matches_analytic_gaussian_multipoles() {
    // n_L(r) = r^L exp(-a r^2): v_L(r) = 4 pi/(2L+1) [r^-(L+1) J_(L+1)(r)
    // + r^L exp(-a r^2)/(2a)], E_L = 4 pi/(2L+1) Gamma(L+3/2) / (4a (2a)^(L+3/2)).
    let a = 1.5;
    let (r, rab) = log_mesh(12.0, 0.01, 1700);
    let mut worst_v = 0.0_f64;
    let mut worst_e = 0.0_f64;
    for l in 0..=6usize {
        let n: Vec<f64> = r
            .iter()
            .map(|&r| r.powi(l as i32) * (-a * r * r).exp())
            .collect();
        let v = multipole_potential(&r, &rab, l, &n).unwrap();
        let alpha = 4.0 * PI / (2 * l + 1) as f64;
        for (k, &rk) in r.iter().enumerate() {
            let exact = alpha
                * (rk.powi(-(l as i32) - 1) * gauss_moment(l + 1, a, rk)
                    + rk.powi(l as i32) * (-a * rk * rk).exp() / (2.0 * a));
            worst_v = worst_v.max((v[k] - exact).abs());
        }
        let gamma = libm::tgamma(l as f64 + 1.5);
        let e_exact = alpha * gamma / (4.0 * a * (2.0 * a).powf(l as f64 + 1.5));
        let e = multipole_energy(&r, &rab, l, &n).unwrap();
        worst_e = worst_e.max((e - e_exact).abs());
        eprintln!(
            "poisson L={l}: E={e:.15e} exact={e_exact:.15e} dE={:.3e}",
            e - e_exact
        );
    }
    eprintln!("poisson: max|v - exact| = {worst_v:.3e}, max|E - exact| = {worst_e:.3e}");
    assert!(worst_v <= 1e-10, "{worst_v:e}");
    assert!(worst_e <= 1e-10, "{worst_e:e}");
}

// ------------------------------------------------ exact derivative (FD)
/// Richardson-extrapolated central difference of `total_ha` along `dir`
/// (one direction per spin), against `sum_s Tr(D^s dir^s)`.
fn fd_check(oc: &PawOneCenter, rho: &[Vec<f64>], dir: &[Vec<f64>], h: f64) -> (f64, f64) {
    let at = |t: f64| {
        let shifted: Vec<Vec<f64>> = rho
            .iter()
            .zip(dir)
            .map(|(r, d)| r.iter().zip(d).map(|(r, d)| r + t * d).collect())
            .collect();
        eval(oc, &shifted).total_ha
    };
    let central = |h: f64| (at(h) - at(-h)) / (2.0 * h);
    let fd = (4.0 * central(0.5 * h) - central(h)) / 3.0;
    let res = eval(oc, rho);
    let analytic: f64 = res
        .d_paw_per_spin
        .iter()
        .zip(dir)
        .map(|(d, x)| dot(d, x))
        .sum();
    (fd, analytic)
}

fn check_derivative(xc: PawXc, nspin: usize) {
    let ls = [0, 0, 1, 2];
    let oc = PawOneCenter::new(
        &sphere(&ls, 0.02, 600),
        xc,
        AngularGrid::lebedev(LebedevOrder::L194),
    )
    .unwrap();
    let nb = oc.channel_count();
    assert_eq!(nb, 10);
    let rho: Vec<Vec<f64>> = if nspin == 1 {
        vec![rho_matrix(nb, 0)]
    } else {
        vec![rho_matrix(nb, 1), rho_matrix(nb, 2)]
    };
    let res = eval(&oc, &rho);
    for d in &res.d_paw_per_spin {
        for i in 0..nb {
            for j in 0..nb {
                assert!(
                    (d[i * nb + j] - d[j * nb + i]).abs() <= 1e-13 * d[i * nb + j].abs().max(1.0)
                );
            }
        }
    }
    let dirs: Vec<Vec<Vec<f64>>> = if nspin == 1 {
        vec![vec![direction(nb, 0.3)], vec![direction(nb, 1.7)]]
    } else {
        let zero = vec![0.0; nb * nb];
        vec![
            vec![direction(nb, 0.3), direction(nb, 2.1)],
            vec![direction(nb, 1.7), zero.clone()],
            vec![zero, direction(nb, 0.9)],
        ]
    };
    for dir in &dirs {
        let (fd, an) = fd_check(&oc, &rho, dir, 1e-3);
        let rel = (fd - an).abs() / an.abs();
        eprintln!(
            "FD {xc:?} nspin={nspin}: E={:.12} fd={fd:.15e} analytic={an:.15e} abs={:.3e} rel={rel:.3e}",
            res.total_ha,
            (fd - an).abs()
        );
        assert!(rel <= 1e-8, "{xc:?} nspin={nspin}: rel {rel:e}");
        assert!(
            (fd - an).abs() <= 1e-10,
            "{xc:?} nspin={nspin}: abs {:e}",
            (fd - an).abs()
        );
    }
}

#[test]
fn paw_onecentre_derivative_fd_lda_pz_unpolarized() {
    check_derivative(PawXc::LdaPz, 1);
}
#[test]
fn paw_onecentre_derivative_fd_lda_pw_unpolarized() {
    check_derivative(PawXc::LdaPw, 1);
}
#[test]
fn paw_onecentre_derivative_fd_lda_pw_collinear() {
    check_derivative(PawXc::LdaPw, 2);
}
#[test]
fn paw_onecentre_derivative_fd_pbe_unpolarized() {
    check_derivative(PawXc::Pbe, 1);
}
#[test]
fn paw_onecentre_derivative_fd_pbe_collinear() {
    check_derivative(PawXc::Pbe, 2);
}

#[test]
fn paw_onecentre_collinear_equal_spins_match_unpolarized() {
    // rho_up = rho_down = rho/2 must reproduce the unpolarized energy and
    // D^up = D^down = D (PW92 and PBE are spin-scaled consistently).
    for xc in [PawXc::LdaPw, PawXc::Pbe] {
        let oc = PawOneCenter::new(
            &sphere(&[0, 0, 1, 2], 0.02, 600),
            xc,
            AngularGrid::lebedev(LebedevOrder::L194),
        )
        .unwrap();
        let nb = oc.channel_count();
        let rho = rho_matrix(nb, 0);
        let half: Vec<f64> = rho.iter().map(|x| 0.5 * x).collect();
        let u = eval(&oc, &[rho]);
        let p = eval(&oc, &[half.clone(), half]);
        let de = (u.total_ha - p.total_ha).abs();
        let dd = u.d_paw_per_spin[0]
            .iter()
            .zip(&p.d_paw_per_spin[0])
            .chain(u.d_paw_per_spin[0].iter().zip(&p.d_paw_per_spin[1]))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        eprintln!("{xc:?}: |E_unpol - E_spin| = {de:.3e}, max|D diff| = {dd:.3e}");
        assert!(de <= 1e-12 && dd <= 1e-12);
    }
}

#[test]
fn paw_onecentre_energy_only_is_bit_identical_to_the_full_evaluation() {
    // PAW-SPEED 2: the energy-only path used at rho_out returns the same bits
    // as the energy fields of the full evaluation, for every functional and
    // spin layout, at a regular occupancy, at the zero occupancy (screened
    // points only from the core) and at an indefinite occupancy (negative
    // pseudo densities, screening active).
    for (xc, nspin) in [
        (PawXc::LdaPz, 1),
        (PawXc::LdaPw, 1),
        (PawXc::LdaPw, 2),
        (PawXc::Pbe, 1),
        (PawXc::Pbe, 2),
    ] {
        let oc = PawOneCenter::new(
            &sphere(&[0, 0, 1, 2], 0.02, 600),
            xc,
            AngularGrid::lebedev(LebedevOrder::L194),
        )
        .unwrap();
        let nb = oc.channel_count();
        let regular: Vec<Vec<f64>> = (0..nspin).map(|s| rho_matrix(nb, s + nspin - 1)).collect();
        let zero = vec![vec![0.0; nb * nb]; nspin];
        let indefinite: Vec<Vec<f64>> = (0..nspin)
            .map(|s| {
                direction(nb, 0.7 + s as f64)
                    .iter()
                    .map(|v| -20.0 * v)
                    .collect()
            })
            .collect();
        for (label, rho) in [
            ("regular", regular),
            ("zero", zero),
            ("indefinite", indefinite),
        ] {
            let full = oc.evaluate(&rho);
            let energy = oc.evaluate_energy(&rho);
            match (full, energy) {
                (Ok(f), Ok(e)) => {
                    let bits = |v: f64| v.to_bits();
                    let (hae, hps) = oc.hartree_energies(&rho).unwrap();
                    assert_eq!(
                        bits(f.hartree_ae_ha),
                        bits(hae),
                        "{xc:?} {label} Hartree AE"
                    );
                    assert_eq!(
                        bits(f.hartree_ps_ha),
                        bits(hps),
                        "{xc:?} {label} Hartree PS"
                    );
                    for (a, b) in [
                        (f.hartree_ae_ha, e.hartree_ae_ha),
                        (f.hartree_ps_ha, e.hartree_ps_ha),
                        (f.xc_ae_ha, e.xc_ae_ha),
                        (f.xc_ps_ha, e.xc_ps_ha),
                        (f.energy_hartree_ha, e.energy_hartree_ha),
                        (f.energy_xc_ha, e.energy_xc_ha),
                        (f.total_ha, e.total_ha),
                    ] {
                        assert_eq!(bits(a), bits(b), "{xc:?} nspin={nspin} {label}");
                    }
                }
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string()),
                (f, e) => panic!(
                    "{xc:?} nspin={nspin} {label}: full ok={} energy ok={}",
                    f.is_ok(),
                    e.is_ok()
                ),
            }
        }
    }
}

/// PAW-SPEED 2 acceptance at fixed occupancy on real datasets
/// (`BAANDI_PAW_UPF=a.UPF:b.UPF`, PSlibrary/PseudoDojo PAW; not committed):
/// the energy-only evaluation returns the bits of the full evaluation's AE,
/// PS and difference energies, unpolarized and collinear, at anisotropic
/// occupancies (unequal m weights and off-diagonal couplings). Release:
/// `BAANDI_PAW_UPF=... cargo test --release -p dft-physics --test
/// paw_one_center real_upf_energy_only -- --ignored --nocapture`.
#[test]
#[ignore = "needs real PAW UPF files"]
fn real_upf_energy_only_is_bit_identical() {
    let Ok(paths) = std::env::var("BAANDI_PAW_UPF") else {
        panic!("set BAANDI_PAW_UPF");
    };
    for path in paths.split(':') {
        let text = std::fs::read_to_string(path).unwrap();
        let pp = dft_upf::parse_upf_any_class(&text).unwrap();
        let s = PawSphere::from_upf(&pp).unwrap();
        let occ = pp.paw().unwrap().occupations.clone();
        let mut xcs = vec![PawXc::Pbe, PawXc::LdaPw];
        if dft_upf::functional_is_lda_pz(pp.functional()) {
            xcs.push(PawXc::LdaPz);
        }
        for xc in xcs {
            let oc = PawOneCenter::new(&s, xc, AngularGrid::lebedev(LebedevOrder::L302)).unwrap();
            let nb = oc.channel_count();
            let mut rho = vec![0.0; nb * nb];
            for (i, &(a, l, m)) in oc.channels().iter().enumerate() {
                rho[i * nb + i] =
                    occ[a] / (2 * l + 1) as f64 * (1.0 + 0.3 * m as f64 / (l.max(1)) as f64);
            }
            let d = direction(nb, 0.37);
            let aniso: Vec<f64> = rho.iter().zip(&d).map(|(r, d)| r + 0.2 * d).collect();
            let spins: Vec<Vec<Vec<f64>>> = if xc == PawXc::LdaPz {
                vec![vec![aniso.clone()]]
            } else {
                vec![
                    vec![aniso.clone()],
                    vec![
                        aniso.iter().map(|v| 0.6 * v).collect(),
                        aniso.iter().map(|v| 0.4 * v).collect(),
                    ],
                ]
            };
            for r in spins {
                let f = oc.evaluate(&r).unwrap();
                let e = oc.evaluate_energy(&r).unwrap();
                let pairs = [
                    (f.hartree_ae_ha, e.hartree_ae_ha),
                    (f.hartree_ps_ha, e.hartree_ps_ha),
                    (f.xc_ae_ha, e.xc_ae_ha),
                    (f.xc_ps_ha, e.xc_ps_ha),
                    (f.energy_hartree_ha, e.energy_hartree_ha),
                    (f.energy_xc_ha, e.energy_xc_ha),
                    (f.total_ha, e.total_ha),
                ];
                println!(
                    "PAW-SPEED 2 {path} {xc:?} nspin {}: Delta E = {:.15} Ha, all 7 energies bit-identical: {}",
                    r.len(),
                    e.total_ha,
                    pairs.iter().all(|(a, b)| a.to_bits() == b.to_bits())
                );
                for (a, b) in pairs {
                    assert_eq!(a.to_bits(), b.to_bits(), "{path} {xc:?} nspin {}", r.len());
                }
            }
        }
    }
}

/// Full results (energies and every `D` entry) as bits.
fn result_bits(r: &PawOneCenterResult) -> Vec<u64> {
    [
        r.hartree_ae_ha,
        r.hartree_ps_ha,
        r.xc_ae_ha,
        r.xc_ps_ha,
        r.total_ha,
    ]
    .into_iter()
    .chain(r.d_paw_per_spin.iter().flatten().copied())
    .map(f64::to_bits)
    .collect()
}

/// Evaluate under `PAW_XC_UNPOLARIZED_C=mode`.
fn with_c_path(oc: &PawOneCenter, rho: &[Vec<f64>], mode: &str) -> PawOneCenterResult {
    let config =
        dft_numerics::switches::RunConfig::from_pairs(&[("paw_xc_unpolarized_c", mode)]).unwrap();
    let _scope = config.enter();
    oc.evaluate(rho).unwrap()
}

#[test]
fn paw_onecentre_pbe_c_polarized_path_is_bit_identical() {
    // PAW-SPEED 4: the unpolarized PBE correlation through the library's
    // polarized path with equal channels gives the bits of the direct
    // unpolarized path (energies and D^PAW) at regular, zero and indefinite
    // occupancies (screened points and vanishing gradients included).
    let oc = PawOneCenter::new(
        &sphere(&[0, 0, 1, 2], 0.02, 600),
        PawXc::Pbe,
        AngularGrid::lebedev(LebedevOrder::L194),
    )
    .unwrap();
    let nb = oc.channel_count();
    let regular = vec![rho_matrix(nb, 0)];
    let zero = vec![vec![0.0; nb * nb]];
    let indefinite = vec![direction(nb, 0.7).iter().map(|v| -20.0 * v).collect()];
    for (label, rho) in [
        ("regular", regular),
        ("zero", zero),
        ("indefinite", indefinite),
    ] {
        let a = with_c_path(&oc, &rho, "direct");
        let b = with_c_path(&oc, &rho, "polarized");
        assert_eq!(result_bits(&a), result_bits(&b), "{label}");
    }
}

/// PAW-SPEED 4 acceptance on real datasets (`BAANDI_PAW_UPF`, ignored):
/// direct vs polarized PBE correlation path, unpolarized PBE, anisotropic
/// occupancy: every energy and D^PAW entry bit-identical. Release:
/// `BAANDI_PAW_UPF=... cargo test --release -p dft-physics --test
/// paw_one_center real_upf_pbe_c -- --ignored --nocapture`.
#[test]
#[ignore = "needs real PAW UPF files"]
fn real_upf_pbe_c_polarized_path_is_bit_identical() {
    let Ok(paths) = std::env::var("BAANDI_PAW_UPF") else {
        panic!("set BAANDI_PAW_UPF");
    };
    for path in paths.split(':') {
        let text = std::fs::read_to_string(path).unwrap();
        let pp = dft_upf::parse_upf_any_class(&text).unwrap();
        let s = PawSphere::from_upf(&pp).unwrap();
        let occ = pp.paw().unwrap().occupations.clone();
        let oc =
            PawOneCenter::new(&s, PawXc::Pbe, AngularGrid::lebedev(LebedevOrder::L302)).unwrap();
        let nb = oc.channel_count();
        let mut rho = vec![0.0; nb * nb];
        for (i, &(a, l, m)) in oc.channels().iter().enumerate() {
            rho[i * nb + i] =
                occ[a] / (2 * l + 1) as f64 * (1.0 + 0.3 * m as f64 / (l.max(1)) as f64);
        }
        let d = direction(nb, 0.37);
        let aniso: Vec<f64> = rho.iter().zip(&d).map(|(r, d)| r + 0.2 * d).collect();
        for (label, r) in [("atomic", rho), ("anisotropic", aniso)] {
            let t = std::time::Instant::now();
            let a = with_c_path(&oc, std::slice::from_ref(&r), "direct");
            let ta = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let b = with_c_path(&oc, std::slice::from_ref(&r), "polarized");
            let tb = t.elapsed().as_secs_f64();
            let (x, y) = (result_bits(&a), result_bits(&b));
            let same = x.iter().zip(&y).filter(|(a, b)| a == b).count();
            println!(
                "PAW-SPEED 4 {path} {label}: Delta E = {:.15} Ha; {same}/{} values bit-identical; evaluate direct {ta:.3} s, polarized {tb:.3} s",
                b.total_ha,
                x.len()
            );
            assert_eq!(x, y, "{path} {label}");
        }
    }
}

// ------------------------------------------------------- USPP limit
#[test]
fn paw_onecentre_vanishes_in_the_uspp_limit() {
    // AE = PS partial waves, Q = 0 and n_c = n~_c: n1 = n~1, so Delta E = 0
    // and D = 0 identically.
    let mut s = sphere(&[0, 0, 1, 2], 0.02, 600);
    s.ae_wfc = s.ps_wfc.clone();
    s.ae_core = s.ps_core.clone();
    for q in &mut s.aug {
        q.values.iter_mut().for_each(|v| *v = 0.0);
    }
    for xc in [PawXc::LdaPw, PawXc::Pbe] {
        let oc = PawOneCenter::new(&s, xc, AngularGrid::lebedev(LebedevOrder::L194)).unwrap();
        let nb = oc.channel_count();
        let r = eval(&oc, &[rho_matrix(nb, 1), rho_matrix(nb, 2)]);
        let dmax = r
            .d_paw_per_spin
            .iter()
            .flatten()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        eprintln!(
            "USPP limit {xc:?}: Delta E = {:.3e}, max|D| = {dmax:.3e}",
            r.total_ha
        );
        assert!(r.total_ha.abs() <= 1e-13 && dmax <= 1e-13);
    }
}

// ------------------------------------------------------- symmetry
/// Real-harmonic representation `M^l_(m m') = int Y_lm(R^T u) Y_lm'(u) dOmega`
/// (exact by the 302-point rule, degree 29 >= 2l).
fn rotation_blocks(rot: &[[f64; 3]; 3], lmax: usize) -> Vec<Vec<f64>> {
    let g = AngularGrid::lebedev(LebedevOrder::L302);
    (0..=lmax)
        .map(|l| {
            let d = 2 * l + 1;
            let mut m = vec![0.0; d * d];
            for (u, w) in g.points().iter().zip(g.weights()) {
                let rt = [
                    rot[0][0] * u[0] + rot[1][0] * u[1] + rot[2][0] * u[2],
                    rot[0][1] * u[0] + rot[1][1] * u[1] + rot[2][1] * u[2],
                    rot[0][2] * u[0] + rot[1][2] * u[1] + rot[2][2] * u[2],
                ];
                for (a, ma) in (-(l as isize)..=l as isize).enumerate() {
                    let ya = dft_upf::radial::real_spherical_harmonic(l, ma, rt).unwrap();
                    for (b, mb) in (-(l as isize)..=l as isize).enumerate() {
                        let yb = dft_upf::radial::real_spherical_harmonic(l, mb, *u).unwrap();
                        m[a * d + b] += 4.0 * PI * w * ya * yb;
                    }
                }
            }
            m
        })
        .collect()
}

/// Full channel matrix `M` (block diagonal over radial channels).
fn channel_rotation(oc: &PawOneCenter, rot: &[[f64; 3]; 3]) -> Vec<f64> {
    let blocks = rotation_blocks(rot, 3);
    let ch = oc.channels();
    let nb = ch.len();
    let mut m = vec![0.0; nb * nb];
    for (i, &(a, l, mi)) in ch.iter().enumerate() {
        for (j, &(b, lb, mj)) in ch.iter().enumerate() {
            if a == b && l == lb {
                let d = 2 * l + 1;
                m[i * nb + j] =
                    blocks[l][(mi + l as isize) as usize * d + (mj + l as isize) as usize];
            }
        }
    }
    m
}

/// `M^T X M`.
fn congruence(m: &[f64], x: &[f64], nb: usize) -> Vec<f64> {
    let mut t = vec![0.0; nb * nb];
    for i in 0..nb {
        for j in 0..nb {
            t[i * nb + j] = (0..nb).map(|k| x[i * nb + k] * m[k * nb + j]).sum();
        }
    }
    let mut out = vec![0.0; nb * nb];
    for i in 0..nb {
        for j in 0..nb {
            out[i * nb + j] = (0..nb).map(|k| m[k * nb + i] * t[k * nb + j]).sum();
        }
    }
    out
}

fn rotation(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [x, y, z] = [axis[0] / n, axis[1] / n, axis[2] / n];
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

#[test]
fn paw_onecentre_rotated_atom_gives_the_same_energy() {
    let ls = [0, 0, 1, 2];
    for xc in [PawXc::LdaPw, PawXc::Pbe] {
        let oc = PawOneCenter::new(
            &sphere(&ls, 0.02, 600),
            xc,
            AngularGrid::lebedev(LebedevOrder::L194),
        )
        .unwrap();
        let nb = oc.channel_count();
        let rho = vec![rho_matrix(nb, 1), rho_matrix(nb, 2)];
        let base = eval(&oc, &rho);
        // Octahedral rotations map the Lebedev grid onto itself: energy and
        // D transform exactly (to rounding).
        for (name, rot) in [
            ("C4z", rotation([0.0, 0.0, 1.0], 0.5 * PI)),
            ("C3[111]", rotation([1.0, 1.0, 1.0], 2.0 * PI / 3.0)),
            ("C2[110]", rotation([1.0, 1.0, 0.0], PI)),
        ] {
            let m = channel_rotation(&oc, &rot);
            let rotated: Vec<Vec<f64>> = rho.iter().map(|x| congruence(&m, x, nb)).collect();
            let r = eval(&oc, &rotated);
            let de = (r.total_ha - base.total_ha).abs();
            let mut dd = 0.0_f64;
            for s in 0..2 {
                let expect = congruence(&m, &base.d_paw_per_spin[s], nb);
                for (a, b) in expect.iter().zip(&r.d_paw_per_spin[s]) {
                    dd = dd.max((a - b).abs());
                }
            }
            eprintln!("{xc:?} {name}: |dE| = {de:.3e}, max|D' - M^T D M| = {dd:.3e}");
            assert!(de <= 1e-12 && dd <= 1e-12, "{name}: {de:e} {dd:e}");
        }
        // A generic rotation: the Hartree term (radial multipoles) is exactly
        // invariant. The XC term is invariant only up to the angular-rule
        // error, which is the subject of the (ignored, failing on synthetic
        // data) Lebedev convergence gate below; here it is reported only.
        let rot = rotation([0.3, -0.5, 0.8], 0.77);
        let m = channel_rotation(&oc, &rot);
        let rotated: Vec<Vec<f64>> = rho.iter().map(|x| congruence(&m, x, nb)).collect();
        let r = eval(&oc, &rotated);
        let dh = (r.energy_hartree_ha - base.energy_hartree_ha).abs();
        let dx = (r.energy_xc_ha - base.energy_xc_ha).abs();
        eprintln!(
            "{xc:?} generic rotation: |dE_H| = {dh:.3e}, |dE_xc| = {dx:.3e} (angular-rule error, not asserted)"
        );
        assert!(dh <= 1e-12, "{dh:e}");
    }
}

// ------------------------------------- per-operation derivative covariance
// USPP/PAW symmetry validation specification (draft PR #214, section 4
// item 3: PAW one-centre covariance). Crystal symmetry is not enabled for PAW runs; this pins
// what a future Wigner-D symmetrization needs from the one-centre term, for
// individual operations of the Lebedev grid's own group (Oh, proper and
// improper), the grid held fixed (L194):
// (a) energy invariance E(M^T rho M) = E(rho);
// (b) directional energy difference E(rho + h X) - E(rho - h X) invariant
//     under (rho, X) -> (M^T rho M, M^T X M);
// (c) the potential contraction sum_s Tr(D^s X^s), evaluated in the packed
//     upper-triangle layout of the engine's PAW mixing vector (`i <= j`,
//     row-major, spin outer) with explicit multiplicities 1 (diagonal) and
//     2 (off-diagonal), invariant under the same map; at the base state it
//     equals the full trace and the Richardson FD derivative of (b), so the
//     invariance of (b) and (c) carries the FD identity to every image;
// (d) D covariance D(M^T rho M) = M^T D(rho) M.
// rho and X are dense: nonzero cross-l and off-diagonal entries (asserted).
// Controls: a transposed rotation (rho by M, X by M^T, or D compared with
// M D M^T) must fail for operations of order > 2 (an involution has
// M = M^T by construction, so it cannot detect this); dropping the
// off-diagonal multiplicity must fail for every operation.

/// Packed `(i, j, multiplicity)` with `i <= j`, row-major (the order of the
/// engine's `PawState::for_each_packed` within one atom and spin).
fn packed_layout(nb: usize) -> Vec<(usize, usize, f64)> {
    let mut out = Vec::with_capacity(nb * (nb + 1) / 2);
    for i in 0..nb {
        for j in i..nb {
            out.push((i, j, if i == j { 1.0 } else { 2.0 }));
        }
    }
    out
}

/// `sum_s sum_(i<=j) mult D^s_ij X^s_ij`; `off_factor` replaces the
/// off-diagonal multiplicity (2 is correct; 1 is the control).
fn packed_contraction(d: &[Vec<f64>], x: &[Vec<f64>], nb: usize, off_factor: f64) -> f64 {
    let layout = packed_layout(nb);
    d.iter()
        .zip(x)
        .map(|(d, x)| {
            layout
                .iter()
                .map(|&(i, j, m)| {
                    let m = if i == j { m } else { m / 2.0 * off_factor };
                    m * d[i * nb + j] * x[i * nb + j]
                })
                .sum::<f64>()
        })
        .sum()
}

fn transposed(m: &[f64], nb: usize) -> Vec<f64> {
    let mut t = vec![0.0; nb * nb];
    for i in 0..nb {
        for j in 0..nb {
            t[j * nb + i] = m[i * nb + j];
        }
    }
    t
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

#[test]
fn paw_onecentre_directional_derivative_is_covariant_per_operation() {
    let ls = [0, 0, 1, 2];
    let mirror = |n: [f64; 3]| -> [[f64; 3]; 3] {
        let s: f64 = n.iter().map(|v| v * v).sum();
        std::array::from_fn(|i| {
            std::array::from_fn(|j| f64::from(u8::from(i == j)) - 2.0 * n[i] * n[j] / s)
        })
    };
    let times = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    };
    let inversion = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    // (name, rotation, order > 2)
    let ops: Vec<(&str, [[f64; 3]; 3], bool)> = vec![
        ("C4z", rotation([0.0, 0.0, 1.0], 0.5 * PI), true),
        ("C3[111]", rotation([1.0, 1.0, 1.0], 2.0 * PI / 3.0), true),
        ("C2[110]", rotation([1.0, 1.0, 0.0], PI), false),
        ("inversion", inversion, false),
        ("mirror z", mirror([0.0, 0.0, 1.0]), false),
        ("mirror [1-10]", mirror([1.0, -1.0, 0.0]), false),
        (
            "S4z",
            times(mirror([0.0, 0.0, 1.0]), rotation([0.0, 0.0, 1.0], 0.5 * PI)),
            true,
        ),
        (
            "S6[111]",
            times(inversion, rotation([1.0, 1.0, 1.0], 2.0 * PI / 3.0)),
            true,
        ),
    ];
    let h = 1e-3;
    for xc in [PawXc::LdaPw, PawXc::Pbe] {
        let oc = PawOneCenter::new(
            &sphere(&ls, 0.02, 600),
            xc,
            AngularGrid::lebedev(LebedevOrder::L194),
        )
        .unwrap();
        let nb = oc.channel_count();
        assert_eq!(packed_layout(nb).len(), nb * (nb + 1) / 2);
        let rho = vec![rho_matrix(nb, 1), rho_matrix(nb, 2)];
        let dir = vec![direction(nb, 0.3), direction(nb, 2.1)];
        // Nonzero cross-l and off-diagonal content in rho, X and D.
        let ch = oc.channels().to_vec();
        let cross = |m: &[f64]| {
            let mut c = 0.0_f64;
            for (i, a) in ch.iter().enumerate() {
                for (j, b) in ch.iter().enumerate() {
                    if a.1 != b.1 {
                        c = c.max(m[i * nb + j].abs());
                    }
                }
            }
            c
        };
        let base = eval(&oc, &rho);
        for (label, m) in [
            ("rho", &rho[0]),
            ("X", &dir[0]),
            ("D", &base.d_paw_per_spin[0]),
        ] {
            assert!(cross(m) > 1e-4, "{xc:?}: {label} has no cross-l content");
        }
        let at = |r: &[Vec<f64>], x: &[Vec<f64>], t: f64| {
            let shifted: Vec<Vec<f64>> = r
                .iter()
                .zip(x)
                .map(|(r, x)| r.iter().zip(x).map(|(r, x)| r + t * x).collect())
                .collect();
            eval(&oc, &shifted).total_ha
        };
        let diff = |r: &[Vec<f64>], x: &[Vec<f64>], h: f64| at(r, x, h) - at(r, x, -h);
        let fd = |r: &[Vec<f64>], x: &[Vec<f64>]| {
            let c = |h: f64| diff(r, x, h) / (2.0 * h);
            (4.0 * c(0.5 * h) - c(h)) / 3.0
        };
        let base_diff = diff(&rho, &dir, h);
        let base_contraction = packed_contraction(&base.d_paw_per_spin, &dir, nb, 2.0);
        let full_trace: f64 = base
            .d_paw_per_spin
            .iter()
            .zip(&dir)
            .map(|(d, x)| dot(d, x))
            .sum();
        let missing = packed_contraction(&base.d_paw_per_spin, &dir, nb, 1.0);
        let packed_vs_trace = (base_contraction - full_trace).abs() / full_trace.abs();
        let missing_rel = (missing - full_trace).abs() / full_trace.abs();
        let base_fd = fd(&rho, &dir);
        let fd_rel = (base_fd - base_contraction).abs() / base_contraction.abs();
        eprintln!(
            "{xc:?}: E = {:.12}, packed contraction {base_contraction:.15e}, |packed - trace|/|trace| = {packed_vs_trace:.2e}, FD rel {fd_rel:.2e}; control without off-diagonal factor: rel {missing_rel:.2e}",
            base.total_ha
        );
        assert!(packed_vs_trace <= 1e-14, "{packed_vs_trace:e}");
        assert!(fd_rel <= 1e-8, "{fd_rel:e}");
        assert!(
            missing_rel > 1e-3,
            "missing off-diagonal factor not detected"
        );
        for (name, rot, higher_order) in &ops {
            let m = channel_rotation(&oc, rot);
            let mt = transposed(&m, nb);
            let rho_r: Vec<Vec<f64>> = rho.iter().map(|x| congruence(&m, x, nb)).collect();
            let dir_r: Vec<Vec<f64>> = dir.iter().map(|x| congruence(&m, x, nb)).collect();
            let r = eval(&oc, &rho_r);
            let de = (r.total_ha - base.total_ha).abs();
            let ddiff = (diff(&rho_r, &dir_r, h) - base_diff).abs();
            let contraction = packed_contraction(&r.d_paw_per_spin, &dir_r, nb, 2.0);
            let dc = (contraction - base_contraction).abs() / base_contraction.abs();
            let mut dd = 0.0_f64;
            let mut dd_wrong = 0.0_f64;
            for s in 0..2 {
                let d = &r.d_paw_per_spin[s];
                dd = dd.max(max_abs_diff(
                    d,
                    &congruence(&m, &base.d_paw_per_spin[s], nb),
                ));
                dd_wrong = dd_wrong.max(max_abs_diff(
                    d,
                    &congruence(&mt, &base.d_paw_per_spin[s], nb),
                ));
            }
            // Control: rho rotated by M, the direction by the transpose.
            let dir_t: Vec<Vec<f64>> = dir.iter().map(|x| congruence(&mt, x, nb)).collect();
            let wrong = packed_contraction(&r.d_paw_per_spin, &dir_t, nb, 2.0);
            let dc_wrong = (wrong - base_contraction).abs() / base_contraction.abs();
            let missing_r = packed_contraction(&r.d_paw_per_spin, &dir_r, nb, 1.0);
            let missing_rel_r = (missing_r - contraction).abs() / contraction.abs();
            eprintln!(
                "{xc:?} {name}: |dE| {de:.2e}, |d(E(+h)-E(-h))| {ddiff:.2e}, contraction rel {dc:.2e}, max|D' - M^T D M| {dd:.2e}; controls: transposed D {dd_wrong:.2e}, transposed X {dc_wrong:.2e}, no off-diagonal factor {missing_rel_r:.2e}"
            );
            assert!(de <= 1e-12, "{name}: {de:e}");
            assert!(ddiff <= 1e-12, "{name}: {ddiff:e}");
            assert!(dc <= 1e-12, "{name}: {dc:e}");
            assert!(dd <= 1e-12, "{name}: {dd:e}");
            assert!(missing_rel_r > 1e-3, "{name}: missing factor not detected");
            if *higher_order {
                assert!(
                    dd_wrong > 1e-6,
                    "{name}: transposed D not detected {dd_wrong:e}"
                );
                assert!(
                    dc_wrong > 1e-6,
                    "{name}: transposed X not detected {dc_wrong:e}"
                );
            } else {
                // An involution: M^T = M, the control is identical by construction.
                assert!(dd_wrong <= 1e-12 && dc_wrong <= 1e-12, "{name}: involution");
            }
        }
    }
}

/// Spin-exchange operations (`SpinAction::Swap`, antiferromagnetic
/// symmetry; `docs/roadmap/uspp-paw-symmetry-spec.md`). A symmetrizer that
/// handles a spin-swapping operation must map spin up of the image to the
/// rotated spin down of the source: `rho'_up = M^T rho_down M`,
/// `rho'_down = M^T rho_up M`. Checked on a magnetized collinear state: the
/// one-centre energy is invariant, `D^PAW` follows with the spins exchanged,
/// and the directional contraction is unchanged. Control: rotating without
/// the exchange gives a different `D^PAW` per spin (the magnetization
/// matters). No production symmetrizer exists; this pins the convention.
#[test]
fn paw_onecentre_spin_exchange_operations_swap_d_per_spin() {
    let ls = [0, 0, 1, 2];
    let inversion = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let ops: Vec<(&str, [[f64; 3]; 3])> = vec![
        ("E'", identity),
        ("C4z'", rotation([0.0, 0.0, 1.0], 0.5 * PI)),
        ("C3[111]'", rotation([1.0, 1.0, 1.0], 2.0 * PI / 3.0)),
        ("inversion'", inversion),
    ];
    for xc in [PawXc::LdaPw, PawXc::Pbe] {
        let oc = PawOneCenter::new(
            &sphere(&ls, 0.02, 600),
            xc,
            AngularGrid::lebedev(LebedevOrder::L194),
        )
        .unwrap();
        let nb = oc.channel_count();
        let rho = vec![rho_matrix(nb, 1), rho_matrix(nb, 2)];
        let dir = vec![direction(nb, 0.3), direction(nb, 2.1)];
        let base = eval(&oc, &rho);
        let magnetization = max_abs_diff(&rho[0], &rho[1]);
        let d_split = max_abs_diff(&base.d_paw_per_spin[0], &base.d_paw_per_spin[1]);
        assert!(
            magnetization > 1e-2 && d_split > 1e-3,
            "{xc:?}: not magnetized"
        );
        let base_contraction = packed_contraction(&base.d_paw_per_spin, &dir, nb, 2.0);
        for (name, rot) in &ops {
            let m = channel_rotation(&oc, rot);
            let swap = |v: &[Vec<f64>]| vec![congruence(&m, &v[1], nb), congruence(&m, &v[0], nb)];
            let r = eval(&oc, &swap(&rho));
            let de = (r.total_ha - base.total_ha).abs();
            let expected = swap(&base.d_paw_per_spin);
            let dd = (0..2)
                .map(|s| max_abs_diff(&r.d_paw_per_spin[s], &expected[s]))
                .fold(0.0_f64, f64::max);
            let contraction = packed_contraction(&r.d_paw_per_spin, &swap(&dir), nb, 2.0);
            let dc = (contraction - base_contraction).abs() / base_contraction.abs();
            // Control: the spatial part only, spins not exchanged.
            let no_swap = (0..2)
                .map(|s| {
                    max_abs_diff(
                        &r.d_paw_per_spin[s],
                        &congruence(&m, &base.d_paw_per_spin[s], nb),
                    )
                })
                .fold(0.0_f64, f64::max);
            eprintln!(
                "{xc:?} {name}: |dE| {de:.2e}, max|D' - swap(M^T D M)| {dd:.2e}, contraction rel {dc:.2e}; control without the exchange {no_swap:.2e} (|rho_up - rho_down| {magnetization:.2e})"
            );
            assert!(de <= 1e-12, "{name}: {de:e}");
            assert!(dd <= 1e-12, "{name}: {dd:e}");
            assert!(dc <= 1e-12, "{name}: {dc:e}");
            assert!(
                no_swap > 1e-3,
                "{name}: missing exchange not detected {no_swap:e}"
            );
        }
    }
}

// ------------------------------------------------ Lebedev convergence
/// Pre-registered gate (design 11.3 item 3): 110 vs 194 vs 302 points differ
/// by < 1e-9 Ha on nonspherical d/f densities. MEASURED FAILING on this
/// synthetic s/p/d/f dataset (2026-12-01, Mac): |194 - 302| = 1.1e-5 Ha (LDA)
/// and 3.6e-5 Ha (PBE), almost entirely in the AE XC term; against a
/// converged 48x96 product rule, Lebedev-302 is off by 5.5e-8 Ha and 194 by
/// 1.1e-5 Ha (LDA). This is angular-quadrature error of a strongly
/// anisotropic valence density, not a code defect (the octahedral-rotation
/// test is exact). Kept as a gate, not loosened: dev08 runs it with real
/// PSlibrary/PseudoDojo datasets via `real_upf_lebedev_convergence`, and the
/// default order is an open decision.
#[test]
#[ignore = "pre-registered gate fails on synthetic d/f data (1.1e-5 Ha); decision pending"]
fn paw_onecentre_lebedev_convergence_on_d_and_f_densities() {
    let ls = [0, 1, 2, 3];
    for xc in [PawXc::LdaPw, PawXc::Pbe] {
        let s = sphere(&ls, 0.02, 600);
        let mut e = Vec::new();
        for order in [LebedevOrder::L110, LebedevOrder::L194, LebedevOrder::L302] {
            let oc = PawOneCenter::new(&s, xc, AngularGrid::lebedev(order)).unwrap();
            let nb = oc.channel_count();
            let r = eval(&oc, &[rho_matrix(nb, 1), rho_matrix(nb, 2)]);
            e.push(r.total_ha);
        }
        let d1 = (e[0] - e[2]).abs();
        let d2 = (e[1] - e[2]).abs();
        eprintln!(
            "Lebedev {xc:?}: E110={:.15} E194={:.15} E302={:.15} |110-302|={d1:.3e} |194-302|={d2:.3e}",
            e[0], e[1], e[2]
        );
        assert!(d2 < 1e-9, "194 vs 302: {d2:e}");
        assert!(d1 < 1e-9, "110 vs 302: {d1:e}");
    }
}

// ------------------------------------------------ independent oracle
fn compare_with_oracle(
    name: &str,
    xc: PawXc,
    spins: &[usize],
    reference: &oracle::Reference,
) -> (f64, f64) {
    let oc = PawOneCenter::new(
        &sphere(&CHANNEL_L, 0.008, 1800),
        xc,
        AngularGrid::gauss_product(10, 20).unwrap(),
    )
    .unwrap();
    let nb = oc.channel_count();
    let rho: Vec<Vec<f64>> = spins.iter().map(|&s| rho_matrix(nb, s)).collect();
    let r = eval(&oc, &rho);
    let e = [
        (r.hartree_ae_ha - reference.hartree_ae).abs(),
        (r.hartree_ps_ha - reference.hartree_ps).abs(),
        (r.xc_ae_ha - reference.xc_ae).abs(),
        (r.xc_ps_ha - reference.xc_ps).abs(),
    ];
    let mut dh = 0.0_f64;
    for (a, b) in r.d_hartree.iter().zip(reference.d_hartree) {
        dh = dh.max((a - b).abs());
    }
    let mut dx = 0.0_f64;
    for (s, refd) in reference.d_xc.iter().enumerate() {
        for (a, b) in r.d_xc_per_spin[s].iter().zip(refd.iter()) {
            dx = dx.max((a - b).abs());
        }
    }
    eprintln!(
        "oracle {name}: |dE_H_ae|={:.3e} |dE_H_ps|={:.3e} |dE_xc_ae|={:.3e} |dE_xc_ps|={:.3e} max|dD_H|={dh:.3e} max|dD_xc|={dx:.3e}",
        e[0], e[1], e[2], e[3]
    );
    (e.iter().copied().fold(0.0, f64::max), dh.max(dx))
}

#[test]
fn paw_onecentre_matches_independent_oracle_hartree_and_lda() {
    // Gate: Hartree and LDA (PW92, unpolarized and collinear) energies and
    // D_ij within 1e-10 Ha of the stdlib Python oracle.
    for (name, xc, spins, reference) in [
        (
            "lda_pw_unpolarized",
            PawXc::LdaPw,
            &[0usize][..],
            &oracle::LDA_PW_UNPOLARIZED,
        ),
        (
            "lda_pw_collinear",
            PawXc::LdaPw,
            &[1, 2][..],
            &oracle::LDA_PW_COLLINEAR,
        ),
    ] {
        let (e, d) = compare_with_oracle(name, xc, spins, reference);
        assert!(e <= 1e-10, "{name}: energy {e:e}");
        assert!(d <= 1e-10, "{name}: D {d:e}");
    }
    // PZ81 correlation is piecewise at r_s = 1 (a kink in the integrand), so
    // neither side converges to 1e-10 at these resolutions (the oracle alone
    // moves by 2.9e-8 Ha between 16x12 and 24x16 panels): informational only.
    let (e, d) = compare_with_oracle(
        "lda_pz_unpolarized (informational)",
        PawXc::LdaPz,
        &[0],
        &oracle::LDA_PZ_UNPOLARIZED,
    );
    assert!(e <= 1e-6 && d <= 1e-6, "{e:e} {d:e}");
}

// ------------------------------------------------ real datasets (dev08)
/// dev08: same environment as `real_upf_one_center_derivative`; prints the
/// one-centre energy for Lebedev 110/194/302 and a 48x96 product rule with
/// rho from `PP_OCCUPATIONS` and asserts the pre-registered < 1e-9 Ha gate
/// between 194 and 302.
#[test]
#[ignore = "needs real PAW UPF files (dev08)"]
fn real_upf_lebedev_convergence() {
    let Ok(paths) = std::env::var("BAANDI_PAW_UPF") else {
        panic!("set BAANDI_PAW_UPF");
    };
    let mut worst = 0.0_f64;
    for path in paths.split(':') {
        let text = std::fs::read_to_string(path).unwrap();
        let pp = dft_upf::parse_upf_any_class(&text).unwrap();
        let s = PawSphere::from_upf(&pp).unwrap();
        let xc = if dft_upf::functional_is_lda_pz(pp.functional()) {
            PawXc::LdaPz
        } else {
            PawXc::Pbe
        };
        let mut e = Vec::new();
        let grids = [
            AngularGrid::lebedev(LebedevOrder::L110),
            AngularGrid::lebedev(LebedevOrder::L194),
            AngularGrid::lebedev(LebedevOrder::L302),
            AngularGrid::gauss_product(48, 96).unwrap(),
        ];
        for g in grids {
            let oc = PawOneCenter::new(&s, xc, g).unwrap();
            let nb = oc.channel_count();
            let occ = &pp.paw().unwrap().occupations;
            let mut rho = vec![0.0; nb * nb];
            for (i, &(a, l, m)) in oc.channels().iter().enumerate() {
                // Nonspherical: weight the m channels unequally, same trace.
                rho[i * nb + i] =
                    occ[a] / (2 * l + 1) as f64 * (1.0 + 0.3 * m as f64 / (l.max(1)) as f64);
            }
            e.push(eval(&oc, &[rho]).total_ha);
        }
        // Gate (owner decision 2026-12-01): the default 302-point grid against
        // the 48x96 product rule; |194-302| is printed for information.
        let d = (e[1] - e[2]).abs();
        worst = worst.max((e[2] - e[3]).abs());
        println!(
            "{path}: E110={:.12} E194={:.12} E302={:.12} Eprod48x96={:.12} |194-302|={d:.3e} |302-prod|={:.3e}",
            e[0],
            e[1],
            e[2],
            e[3],
            (e[2] - e[3]).abs()
        );
    }
    assert!(worst < 1e-9, "|302 - product| = {worst:e}");
}

/// dev08: `BAANDI_PAW_UPF=<file.UPF>[:<file.UPF>...] cargo test --release -p
/// dft-physics --test paw_one_center real_upf -- --ignored --nocapture`.
/// Builds rho from `PP_OCCUPATIONS` (diagonal, spread over m), prints the
/// one-centre terms and checks D by central differences.
#[test]
#[ignore = "needs real PAW UPF files (dev08)"]
fn real_upf_one_center_derivative() {
    let Ok(paths) = std::env::var("BAANDI_PAW_UPF") else {
        panic!("set BAANDI_PAW_UPF");
    };
    // Gate (owner review of #125): the analytic D_ij must match the
    // Richardson central difference of E_1c within 1e-10 Ha in absolute
    // value on every file and direction; printing alone is not a check.
    const GATE_ABS_HA: f64 = 1e-10;
    let mut worst: (f64, String) = (0.0, String::new());
    for path in paths.split(':') {
        let text = std::fs::read_to_string(path).unwrap();
        let pp = dft_upf::parse_upf_any_class(&text).unwrap();
        let s = PawSphere::from_upf(&pp).unwrap();
        let pbe = !dft_upf::functional_is_lda_pz(pp.functional());
        let xc = if pbe { PawXc::Pbe } else { PawXc::LdaPz };
        let oc = PawOneCenter::new(&s, xc, AngularGrid::lebedev(LebedevOrder::L302)).unwrap();
        let nb = oc.channel_count();
        let occ = &pp.paw().unwrap().occupations;
        let mut rho = vec![0.0; nb * nb];
        for (i, &(a, l, _)) in oc.channels().iter().enumerate() {
            rho[i * nb + i] = occ[a] / (2 * l + 1) as f64;
        }
        let res = eval(&oc, std::slice::from_ref(&rho));
        // Gate (owner decision A, 2026-12-01, after the dev08 step ladder on #125
        // showed roundoff-dominated FD errors ~ eps |E_1c| / h): for each of three
        // directions the FD error is taken at the best step of a fixed geometric
        // ladder; the file error is the worst direction. The ladder is in
        // occupation units (rho_ij is dimensionless), fixed before the data and
        // identical for every element: no material-specific constant. A
        // truncation check compares the Richardson values at the largest step
        // and at twice that step; it must also stay below the gate.
        const LADDER: [f64; 5] = [4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4];
        let mut file_worst = 0.0_f64;
        let mut trunc_worst = 0.0_f64;
        let mut raw_worst = 0.0_f64;
        for seed in [0.3, 0.7, 1.1] {
            let dvec = direction(nb, seed);
            let mut errs = Vec::with_capacity(LADDER.len());
            for &h in &LADDER {
                let (f, a) = fd_check(
                    &oc,
                    std::slice::from_ref(&rho),
                    std::slice::from_ref(&dvec),
                    h,
                );
                errs.push((f - a).abs());
            }
            let best = errs.iter().cloned().fold(f64::INFINITY, f64::min);
            file_worst = file_worst.max(best);
            let (f2, _) = fd_check(
                &oc,
                std::slice::from_ref(&rho),
                std::slice::from_ref(&dvec),
                2.0 * LADDER[0],
            );
            let (f1, _) = fd_check(
                &oc,
                std::slice::from_ref(&rho),
                std::slice::from_ref(&dvec),
                LADDER[0],
            );
            // Owner decision A (2026-12-01): the Richardson value RE(h) has
            // truncation error T(h) = C h^4, so RE(2h) - RE(h) = 15 T(h); the
            // standard estimate is |RE(2h) - RE(h)| / 15 (method order 4). The raw
            // difference also carries the roundoff of both evaluations and is
            // printed for the record. Gate 1e-10 Ha unchanged.
            raw_worst = raw_worst.max((f2 - f1).abs());
            trunc_worst = trunc_worst.max((f2 - f1).abs() / 15.0);
            let shown: Vec<String> = LADDER
                .iter()
                .zip(&errs)
                .map(|(h, e)| format!("h={h:.1e}:{e:.3e}"))
                .collect();
            println!(
                "{path}: dir {seed}: ladder |fd - analytic| (Ha) {} best {best:.3e}",
                shown.join(" ")
            );
        }
        println!(
            "{path}: best-step error (worst direction) {file_worst:.3e} Ha, truncation estimate {trunc_worst:.3e} Ha (raw |RE(2h)-RE(h)| {raw_worst:.3e}), |E_1c|={:.3e} (gate {GATE_ABS_HA:e})",
            res.total_ha.abs()
        );
        let file_worst = file_worst.max(trunc_worst);
        if file_worst > worst.0 {
            worst = (file_worst, path.to_string());
        }
        let dir = direction(nb, 0.3);
        let (fd, an) = fd_check(&oc, std::slice::from_ref(&rho), &[dir], 1e-3);
        println!(
            "{path}: functional={} xc={xc:?} sphere_points={} r_end={:.6} EH={:.12} Exc={:.12} total={:.12} core_energy={:?} fd={fd:.12e} analytic={an:.12e} rel={:.3e}",
            pp.functional(),
            s.r.len(),
            s.r[s.r.len() - 1],
            res.energy_hartree_ha,
            res.energy_xc_ha,
            res.total_ha,
            pp.paw().unwrap().core_energy_ha,
            (fd - an).abs() / an.abs().max(1e-300)
        );
    }
    println!(
        "real_upf_one_center_derivative: worst best-step|truncation error = {:.3e} Ha in {} (gate {GATE_ABS_HA:e})",
        worst.0, worst.1
    );
    assert!(
        worst.0 <= GATE_ABS_HA,
        "D_ij finite-difference gate failed: {:.3e} Ha > {GATE_ABS_HA:e} in {}",
        worst.0,
        worst.1
    );
}

// Generated by: python3 -I scripts/oracles/paw_one_center.py --panels 16 --order 12 --ntheta 10 --nphi 20 --format rust
#[rustfmt::skip]
mod oracle {
    pub struct Reference {
        pub hartree_ae: f64,
        pub hartree_ps: f64,
        pub xc_ae: f64,
        pub xc_ps: f64,
        pub d_hartree: &'static [f64],
        pub d_xc: &'static [&'static [f64]],
    }
    pub const LDA_PZ_UNPOLARIZED: Reference = Reference {
        hartree_ae: 0.7707395333051409,
        hartree_ps: 0.03644813795854064,
        xc_ae: -3.7709433367692293,
        xc_ps: -1.7016253170506854,
        d_hartree: &[0.25371965819151004, 0.16023991282996944, 0.004178865053093635, -0.012026883924012303, -0.011519423296782573, -0.002345399746561708, 0.0004154016213987419, -0.0002189562209975105, 0.00616975869509548, 0.0019475571987387012, 0.16023991282996944, 0.09510713956590229, 0.0023688683166223743, -0.006673595700273951, -0.006465161695177448, -0.001145935617378004, 0.00020354272072514335, -9.196623528777287e-05, 0.00298577322766801, 0.0009641223328162026, 0.004178865053093635, 0.0023688683166223743, 0.302602648083719, 0.00040714602125800837, -0.0020847879113178687, -0.013581428673125064, -0.015382577565694649, -0.00492070244089309, -0.00016015643104697101, -0.004250827773841462, -0.012026883924012303, -0.006673595700273951, 0.00040714602125800826, 0.3040000058339378, 0.0055906075573998685, -0.000160156431046971, 0.002793926610578997, -0.017718106926745785, -0.015927359707981825, -0.0003525232825980386, -0.011519423296782573, -0.006465161695177448, -0.0020847879113178682, 0.005590607557399869, 0.30604588975316677, 0.007066005473292536, -0.00016015643104697101, 0.00708893203159143, -0.016087624130890727, -0.014624321484975502, -0.002345399746561708, -0.001145935617378004, -0.013581428673125064, -0.000160156431046971, 0.007066005473292536, 0.5428242088319996, 0.007491785231692042, 0.003340754204614942, -0.0008423084056667633, -0.0021462789811338137, 0.0004154016213987419, 0.00020354272072514335, -0.015382577565694649, 0.0027939266105789966, -0.00016015643104697101, 0.007491785231692041, 0.5403232290315415, 0.0019558407457985127, -0.0020767149196710554, -0.0014548347134339347, -0.0002189562209975105, -9.196623528777287e-05, -0.00492070244089309, -0.017718106926745785, 0.00708893203159143, 0.003340754204614942, 0.0019558407457985127, 0.5423063544814691, 0.004956764911672121, -0.0022491240595555323, 0.00616975869509548, 0.00298577322766801, -0.000160156431046971, -0.015927359707981825, -0.016087624130890727, -0.0008423084056667635, -0.002076714919671055, 0.00495676491167212, 0.5445275057043636, 0.007320138631826909, 0.0019475571987387008, 0.0009641223328162024, -0.004250827773841462, -0.00035252328259803865, -0.014624321484975502, -0.0021462789811338137, -0.0014548347134339344, -0.0022491240595555323, 0.007320138631826909, 0.542757597440614],
        d_xc: &[&[-0.12477583478715515, -0.09005468161248723, -0.0017059568282254212, 0.004537539829040669, 0.004186795469644139, 0.00199646622969875, -0.00033330612148912075, 0.0005391328950515322, -0.005332426750626735, -0.0015231599501494104, -0.09005468161248723, -0.04189632426885476, -0.000936050564523574, 0.0023898396555274886, 0.002266425288811795, 0.0010061077203426946, -0.000124977996422534, 0.00025519921760517754, -0.002520836664349221, -0.000797376211858817, -0.0017059568282254203, -0.0009360505645235731, -0.11392230186630947, -0.00035063525305444417, 0.0017686412474026219, 0.004503516546625038, 0.006763865244546682, 0.004532290962139696, 0.0005864671428985363, 0.0012802690609214288, 0.004537539829040669, 0.0023898396555274877, -0.0003506352530544447, -0.1144001335966915, -0.004902093340001353, 0.0005864671428985359, 0.0014975511807222897, 0.007688133620542176, 0.007784634894516413, 9.922259416772391e-05, 0.004186795469644139, 0.002266425288811795, 0.0017686412474026227, -0.004902093340001355, -0.11656923191030988, -0.005072337979467456, 0.000586467142898536, -0.0015827049372366072, 0.00696231043288208, 0.006022443712575252, 0.0019964662296987497, 0.001006107720342694, 0.0045035165466250394, 0.0005864671428985355, -0.005072337979467452, -0.19694435971272095, -0.007150349764899618, -0.0031691232711815397, 0.00310364874909704, 0.005559454026212926, -0.00033330612148912086, -0.00012497799642253372, 0.006763865244546681, 0.0014975511807222893, 0.000586467142898535, -0.007150349764899618, -0.19450531860009435, -0.004341227243214852, 0.0010015140973057097, 0.0026783315604166497, 0.0005391328950515307, 0.0002551992176051779, 0.004532290962139697, 0.007688133620542179, -0.0015827049372366055, -0.0031691232711815415, -0.004341227243214852, -0.19584938068640342, -0.005841065127687284, 0.0015124608806529349, -0.005332426750626735, -0.002520836664349221, 0.0005864671428985367, 0.0077846348945164075, 0.006962310432882085, 0.0031036487490970414, 0.0010015140973057095, -0.005841065127687284, -0.19683853817534586, -0.006234740258623503, -0.0015231599501494097, -0.0007973762118588172, 0.0012802690609214306, 9.922259416772407e-05, 0.0060224437125752485, 0.005559454026212927, 0.002678331560416647, 0.001512460880652936, -0.0062347402586235045, -0.19722524876041306]],
    };
    pub const LDA_PW_UNPOLARIZED: Reference = Reference {
        hartree_ae: 0.7707395333051409,
        hartree_ps: 0.03644813795854064,
        xc_ae: -3.7721234509195933,
        xc_ps: -1.7019306637102702,
        d_hartree: &[0.25371965819151004, 0.16023991282996944, 0.004178865053093635, -0.012026883924012303, -0.011519423296782573, -0.002345399746561708, 0.0004154016213987419, -0.0002189562209975105, 0.00616975869509548, 0.0019475571987387012, 0.16023991282996944, 0.09510713956590229, 0.0023688683166223743, -0.006673595700273951, -0.006465161695177448, -0.001145935617378004, 0.00020354272072514335, -9.196623528777287e-05, 0.00298577322766801, 0.0009641223328162026, 0.004178865053093635, 0.0023688683166223743, 0.302602648083719, 0.00040714602125800837, -0.0020847879113178687, -0.013581428673125064, -0.015382577565694649, -0.00492070244089309, -0.00016015643104697101, -0.004250827773841462, -0.012026883924012303, -0.006673595700273951, 0.00040714602125800826, 0.3040000058339378, 0.0055906075573998685, -0.000160156431046971, 0.002793926610578997, -0.017718106926745785, -0.015927359707981825, -0.0003525232825980386, -0.011519423296782573, -0.006465161695177448, -0.0020847879113178682, 0.005590607557399869, 0.30604588975316677, 0.007066005473292536, -0.00016015643104697101, 0.00708893203159143, -0.016087624130890727, -0.014624321484975502, -0.002345399746561708, -0.001145935617378004, -0.013581428673125064, -0.000160156431046971, 0.007066005473292536, 0.5428242088319996, 0.007491785231692042, 0.003340754204614942, -0.0008423084056667633, -0.0021462789811338137, 0.0004154016213987419, 0.00020354272072514335, -0.015382577565694649, 0.0027939266105789966, -0.00016015643104697101, 0.007491785231692041, 0.5403232290315415, 0.0019558407457985127, -0.0020767149196710554, -0.0014548347134339347, -0.0002189562209975105, -9.196623528777287e-05, -0.00492070244089309, -0.017718106926745785, 0.00708893203159143, 0.003340754204614942, 0.0019558407457985127, 0.5423063544814691, 0.004956764911672121, -0.0022491240595555323, 0.00616975869509548, 0.00298577322766801, -0.000160156431046971, -0.015927359707981825, -0.016087624130890727, -0.0008423084056667635, -0.002076714919671055, 0.00495676491167212, 0.5445275057043636, 0.007320138631826909, 0.0019475571987387008, 0.0009641223328162024, -0.004250827773841462, -0.00035252328259803865, -0.014624321484975502, -0.0021462789811338137, -0.0014548347134339344, -0.0022491240595555323, 0.007320138631826909, 0.542757597440614],
        d_xc: &[&[-0.12478770468100592, -0.09007140719054417, -0.0017103195147915567, 0.0045499364992169136, 0.004198444042623031, 0.002002193546521153, -0.0003340735654976286, 0.0005398585928841945, -0.005346458458982736, -0.0015279383421403748, -0.09007140719054417, -0.041894637491783335, -0.0009384148358933934, 0.0023963961787913553, 0.002272647936377623, 0.0010090281723723604, -0.0001253124800325829, 0.00025557202982768706, -0.0025277689384540685, -0.0007998462760646571, -0.0017103195147915578, -0.0009384148358933934, -0.1138885339120563, -0.0003514085977338575, 0.0017737433663972237, 0.00451559794274783, 0.006780739727883297, 0.00454354738641698, 0.0005874167207938237, 0.0012827241933548988, 0.004549936499216914, 0.002396396178791356, -0.00035140859773385774, -0.1143695249266633, -0.004914843360173121, 0.0005874167207938205, 0.0015015151753292122, 0.007707308466389138, 0.00780594760977619, 0.00010021126971239724, 0.004198444042623027, 0.002272647936377623, 0.0017737433663972248, -0.004914843360173121, -0.11654393534030447, -0.005085415551186901, 0.0005874167207938238, -0.001586679060893887, 0.006981162267308106, 0.0060385584158023226, 0.002002193546521154, 0.0010090281723723615, 0.004515597942747833, 0.0005874167207938213, -0.005085415551186901, -0.1968296410701797, -0.00716638552284949, -0.003177734574770192, 0.0031103876590682315, 0.005570943034359857, -0.0003340735654976288, -0.00012531248003258262, 0.0067807397278833005, 0.0015015151753292144, 0.0005874167207938233, -0.007166385522849493, -0.19438477165976625, -0.004350266905446669, 0.0010046400337898015, 0.0026837284693658936, 0.0005398585928841948, 0.0002555720298276862, 0.004543547386416982, 0.007707308466389138, -0.0015866790608938875, -0.003177734574770193, -0.004350266905446669, -0.1957335169600703, -0.005853576805378138, 0.0015173161045583844, -0.005346458458982737, -0.0025277689384540693, 0.0005874167207938239, 0.007805947609776192, 0.006981162267308107, 0.0031103876590682315, 0.0010046400337898008, -0.005853576805378138, -0.19672751744798142, -0.006249558631885469, -0.0015279383421403733, -0.0007998462760646576, 0.0012827241933548968, 0.00010021126971239743, 0.006038558415802326, 0.005570943034359857, 0.0026837284693658927, 0.0015173161045583861, -0.0062495586318854724, -0.19711015136056573]],
    };
    pub const LDA_PW_COLLINEAR: Reference = Reference {
        hartree_ae: 1.138911666727505,
        hartree_ps: 0.05395080594646476,
        xc_ae: -3.94208154290373,
        xc_ps: -1.7433634824941535,
        d_hartree: &[0.30860768410697087, 0.1949086055219849, 0.005078457522098337, -0.014147899275114412, -0.013815990045830532, -0.0027965851739596985, 0.00027703727174557797, -0.00029180614734405176, 0.0074612592521656725, 0.002474444754811128, 0.1949086055219849, 0.11568222609238105, 0.0028724207111375548, -0.007856978208328527, -0.007757609967019682, -0.0013677041488311813, 0.00013704080616311757, -0.00012363916859736742, 0.003611546815348574, 0.0012248165530786739, 0.005078457522098337, 0.0028724207111375548, 0.36797292739998183, 0.0002854860196137547, -0.002485535791094298, -0.016157163303092234, -0.017931782192736702, -0.0057974236635379445, -8.441671885126298e-05, -0.005160097173079677, -0.014147899275114412, -0.007856978208328527, 0.00028548601961375463, 0.369721016279245, 0.0067584081274633554, -8.441671885126297e-05, 0.0036741214854667994, -0.020764292182761067, -0.019065977653856425, -0.0005570229926243371, -0.013815990045830532, -0.007757609967019682, -0.002485535791094297, 0.006758408127463356, 0.37235119428770325, 0.00855545665063691, -8.441671885126298e-05, 0.00850297931071088, -0.019045828177985377, -0.017636406532622332, -0.0027965851739596985, -0.0013677041488311813, -0.016157163303092234, -8.441671885126297e-05, 0.008555456650636912, 0.6602520631968816, 0.00897180686419639, 0.00387451605691218, -0.0012963168249024786, -0.0025978767077715656, 0.00027703727174557797, 0.00013704080616311757, -0.017931782192736702, 0.003674121485466799, -8.441671885126298e-05, 0.008971806864196389, 0.656944936975131, 0.0020449013982904835, -0.00259049761422322, -0.0015272972299259426, -0.00029180614734405176, -0.00012363916859736742, -0.0057974236635379445, -0.020764292182761067, 0.00850297931071088, 0.00387451605691218, 0.0020449013982904835, 0.6594936592393954, 0.005924292999841821, -0.0028034961546023977, 0.0074612592521656725, 0.003611546815348574, -8.441671885126297e-05, -0.019065977653856425, -0.019045828177985377, -0.0012963168249024788, -0.002590497614223219, 0.005924292999841819, 0.6624775628723207, 0.008933193915821595, 0.0024744447548111274, 0.0012248165530786737, -0.005160097173079677, -0.0005570229926243372, -0.017636406532622332, -0.0025978767077715656, -0.0015272972299259426, -0.0028034961546023977, 0.008933193915821595, 0.6602370785585678],
        d_xc: &[&[-0.13019050845436797, -0.09309319029283719, -0.0019195532006209548, 0.004933694372146681, 0.004685549707391308, 0.002253019817326456, -0.00022845926636355684, 0.0006121658381657948, -0.0058566303483754325, -0.001794290858077682, -0.09309319029283719, -0.04337738515090754, -0.001059833061519241, 0.002616005328774049, 0.0025560482740258003, 0.001131606527065235, -7.447907826564656e-05, 0.00028494773602923736, -0.0027652516009932294, -0.000932792807107829, -0.0019195532006209544, -0.0010598330615192407, -0.12447809587363165, -0.0002594985540764881, 0.0019875767634762215, 0.004858758531571636, 0.0071093620305084475, 0.004772933690963784, 0.0005169778727466704, 0.0013419345730115138, 0.004933694372146679, 0.002616005328774049, -0.0002594985540764879, -0.1250722658768673, -0.005364968046542727, 0.0005169778727466692, 0.0013861284237485466, 0.00815157646084426, 0.008452719192690498, 0.00021377751388351605, 0.004685549707391306, 0.002556048274025799, 0.001987576763476222, -0.0053649680465427275, -0.12758880920632037, -0.005538900657146461, 0.0005169778727466697, -0.001782577388721681, 0.007536917058275425, 0.006681475266808173, 0.0022530198173264567, 0.001131606527065237, 0.0048587585315716325, 0.0005169778727466694, -0.005538900657146461, -0.21891466415039362, -0.007664819267713065, -0.0033293870167072017, 0.00350020392324594, 0.006030216371568653, -0.00022845926636355662, -7.447907826564642e-05, 0.007109362030508446, 0.0013861284237485477, 0.0005169778727466698, -0.0076648192677130685, -0.21603441170222082, -0.004342149497782406, 0.0013039364794424247, 0.0028414284586585304, 0.0006121658381657961, 0.00028494773602923747, 0.004772933690963785, 0.008151576460844258, -0.0017825773887216781, -0.003329387016707204, -0.004342149497782406, -0.21757906997361182, -0.00616017857873793, 0.001696716574006643, -0.005856630348375431, -0.0027652516009932303, 0.0005169778727466701, 0.008452719192690498, 0.007536917058275425, 0.0035002039232459414, 0.0013039364794424251, -0.006160178578737931, -0.218968278695059, -0.0068582834298534364, -0.001794290858077682, -0.0009327928071078291, 0.0013419345730115151, 0.00021377751388351623, 0.006681475266808171, 0.006030216371568655, 0.0028414284586585296, 0.0016967165740066426, -0.006858283429853438, -0.21924377516086388], &[-0.12570012316628768, -0.09056697409286103, -0.0017702478732034713, 0.004619690713560705, 0.0043244694565789474, 0.001963364287781519, -0.0001772376489935815, 0.0005053348888856865, -0.005583237586811183, -0.0016781158629291405, -0.09056697409286103, -0.04213762239084496, -0.0009668445863835911, 0.0024420427444776793, 0.0023473006699820487, 0.0009926360834894054, -5.489152566653874e-05, 0.00023280017460597851, -0.0026426499384095636, -0.0008757074607892277, -0.00177024787320347, -0.0009668445863835911, -0.1157353271000283, -0.00020424862087430742, 0.0017342775469913023, 0.004393968464374999, 0.006570259667226778, 0.004461806520697878, 0.000467186959497268, 0.0013174724760641394, 0.004619690713560704, 0.0024420427444776793, -0.00020424862087430734, -0.11639276935988682, -0.005124272905281225, 0.00046718695949726823, 0.0012199078537170652, 0.007747683001783046, 0.00800869416377673, 0.00033943125825816237, 0.004324469456578946, 0.0023473006699820482, 0.0017342775469913027, -0.005124272905281222, -0.1186535276139154, -0.005190695257609641, 0.00046718695949726844, -0.0015894476397816505, 0.0072491221837430835, 0.0063677297674739715, 0.0019633642877815182, 0.0009926360834894062, 0.004393968464374998, 0.0004671869594972686, -0.005190695257609639, -0.2011180145191396, -0.00717671385559214, -0.002854945088870607, 0.0034137244596425236, 0.005734543060485741, -0.00017723764899358198, -5.489152566653887e-05, 0.00657025966722678, 0.0012199078537170661, 0.00046718695949726834, -0.00717671385559214, -0.19833292811407074, -0.003982902593311676, 0.0011777273130895711, 0.002629276918883115, 0.0005053348888856862, 0.00023280017460597878, 0.004461806520697879, 0.007747683001783043, -0.0015894476397816512, -0.0028549450888706073, -0.003982902593311677, -0.20005289446555075, -0.005980532985016734, 0.0014501083680009508, -0.005583237586811183, -0.0026426499384095627, 0.0004671869594972679, 0.00800869416377673, 0.007249122183743087, 0.0034137244596425262, 0.0011777273130895716, -0.005980532985016737, -0.20148381578675878, -0.0067398592526435085, -0.0016781158629291387, -0.0008757074607892286, 0.0013174724760641415, 0.00033943125825816237, 0.0063677297674739715, 0.005734543060485738, 0.0026292769188831157, 0.0014501083680009523, -0.006739859252643514, -0.20155078947314653]],
    };
}

// ------------------------------------------------- LDA-PZ differentiability
/// Owner check (USPP-S3 test change review): BAANDI's PZ81 potential against
/// a central finite difference of the PZ81 energy density `n eps_xc(n)` over
/// densities spanning r_s = 0.2 .. 8, and the values of eps_c on both sides
/// of r_s = 1 (the PZ81 formula switch).
#[test]
fn pz81_potential_matches_fd_except_at_the_rs1_switch() {
    use dft_physics::xc::lda_pz;
    let e = |n: f64| {
        let p = lda_pz(n).unwrap();
        n * p.eps_xc()
    };
    let (mut away, mut near) = (0_f64, 0_f64);
    let mut worst_near = 0.;
    for i in 0..=400 {
        let rs = 0.2 * (40_f64).powf(i as f64 / 400.);
        let n = 3. / (4. * std::f64::consts::PI * rs.powi(3));
        let h = 1e-4 * n;
        let fd1 = (e(n + h) - e(n - h)) / (2. * h);
        let fd2 = (e(n + h / 2.) - e(n - h / 2.)) / h;
        let fd = (4. * fd2 - fd1) / 3.;
        let v = lda_pz(n).unwrap().v_xc();
        let err = (fd - v).abs();
        // The FD stencil straddles r_s = 1 when |r_s - 1| < ~r_s h / (3 n).
        if (rs - 1.).abs() < 1e-3 {
            if err > near {
                near = err;
                worst_near = rs;
            }
        } else {
            away = away.max(err);
        }
    }
    let n1 = 3. / (4. * std::f64::consts::PI);
    let below = lda_pz(n1 * (1. + 1e-12)).unwrap();
    let above = lda_pz(n1 * (1. - 1e-12)).unwrap();
    eprintln!(
        "PZ81: max |v - FD| away from r_s = 1: {away:.3e} Ha; within 1e-3 of r_s = 1: {near:.3e} (r_s = {worst_near:.6}); eps_c jump at r_s = 1: {:.6e} Ha, v_c jump: {:.6e} Ha",
        above.eps_c - below.eps_c,
        above.v_c - below.v_c
    );
    assert!(
        away <= 1e-9,
        "PZ81 potential vs FD away from r_s = 1: {away:e}"
    );
}

/// Owner check: r_s range crossed by the one-centre densities of the
/// synthetic FD gate (`check_derivative`), and the LDA-PZ gate on it.
#[test]
fn pz81_one_centre_fd_gate_and_rs_window() {
    let ls = [0, 0, 1, 2];
    let oc = PawOneCenter::new(
        &sphere(&ls, 0.02, 600),
        PawXc::LdaPz,
        AngularGrid::lebedev(LebedevOrder::L194),
    )
    .unwrap();
    let nb = oc.channel_count();
    let rho = vec![rho_matrix(nb, 0)];
    let st = oc.density_statistics(&rho, 0.9, 1.1).unwrap();
    for (kind, (lo, hi, inside, all)) in ["AE", "PS"].iter().zip(st) {
        let rs = |n: f64| (3. / (4. * std::f64::consts::PI * n)).cbrt();
        eprintln!(
            "PZ81 gate density {kind}: n in [{lo:.4e}, {hi:.4e}] (r_s {:.4} .. {:.4}); points with r_s in [0.9, 1.1]: {inside} of {all}",
            if hi > 0. { rs(hi) } else { f64::NAN },
            if lo > 0. { rs(lo) } else { f64::INFINITY },
        );
    }
    check_derivative(PawXc::LdaPz, 1);
}
