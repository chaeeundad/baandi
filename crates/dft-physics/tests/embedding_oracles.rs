//! Independent physics oracles for Track C electrostatic embedding (ADR 0064).
//!
//! These tests are written from the electrostatics, not from the implementation in
//! `dft_physics::embedding`. The reference periodic potential of a unit point or
//! Gaussian charge is obtained by a direct real-space image sum with a smooth
//! Gaussian window of radius `W` centred on the probe point,
//!
//!   Phi_W(d) = sum_L phi_sigma(|d - L|) exp(-|d - L|^2 / (2 W^2))
//!              - (4 pi / Omega) W^3 / sqrt(W^2 + sigma^2),
//!
//! where `phi_sigma(r) = erf(r / (sqrt 2 sigma)) / r` (or `1/r` for `sigma = 0`) and the
//! subtracted constant is the exact integral of the windowed kernel over all space
//! divided by `Omega` (uniform neutralizing background). By the Poisson summation formula
//! `Phi_W` converges to the zero-mean periodic potential
//! `Phi(d) = sum_{G != 0} 4 pi exp(-sigma^2 G^2 / 2) exp(i G.d) / (Omega G^2)` with an
//! asymptotic error series in powers of `1/W^2` (the Gaussian window acts as a heat
//! kernel on the Fourier transform). The tests evaluate a ladder of `W` values, show the
//! raw convergence explicitly, and Richardson-extrapolate in `1/W^2`. No Ewald split and
//! no reciprocal-space sum is used by the oracle.
//!
//! Background convention checked (ADR 0064 section 1): the MM electrostatic potential is
//! `phi_MM(r) = sum_a q_a [Phi_{sigma_a}(r - R_a) - 2 pi sigma_a^2 / Omega]`, i.e. outside
//! the Gaussian cores it equals the zero-mean potential of the point-charge set with a
//! uniform background. The QM-ion--MM energy is `sum_I Z_I phi_MM(R_I)` and the electron
//! potential energy is `-phi_MM(r)`.
//!
//! All tests are fast in the workspace test profile (optimized + debuginfo); none needs
//! `#[ignore]`.

use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::Cell;
use dft_physics::embedding::{
    self, CesGridInput, EmbeddingConfig, MmCharge, PreparedEmbedding, ewald_qm_mm,
    mm_electronic_forces,
};
use dft_physics::ewald::Ion;
use dft_units::Hartree;
use num_complex::Complex64;
use std::f64::consts::{PI, SQRT_2, TAU};

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// Skew triclinic test cell (lattice vectors as user rows, Bohr).
fn skew_cell() -> Cell {
    Cell::from_user_rows_bohr([[9.0, 0.0, 0.0], [1.3, 8.6, 0.0], [-0.8, 0.9, 9.7]]).unwrap()
}

fn to_cart(cell: &Cell, f: [f64; 3]) -> [f64; 3] {
    cell.fractional_to_cartesian_bohr(f)
}

fn to_frac(cell: &Cell, r: [f64; 3]) -> [f64; 3] {
    let b = cell.reciprocal_columns_inverse_bohr();
    std::array::from_fn(|j| (0..3).map(|c| b[c][j] * r[c]).sum::<f64>() / TAU)
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// Neumaier compensated sum.
#[derive(Default)]
struct Sum {
    s: f64,
    c: f64,
}
impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.s + x;
        if self.s.abs() >= x.abs() {
            self.c += (self.s - t) + x;
        } else {
            self.c += (x - t) + self.s;
        }
        self.s = t;
    }
    fn get(&self) -> f64 {
        self.s + self.c
    }
}

// ---------------------------------------------------------------------------
// Real-space oracle
// ---------------------------------------------------------------------------

/// Potential of an isolated unit charge: Gaussian `(2 pi s^2)^(-3/2) exp(-r^2/2s^2)` or point.
fn phi_isolated(r: f64, sigma: f64) -> f64 {
    if sigma > 0.0 {
        let x = r / (SQRT_2 * sigma);
        if x < 1e-6 {
            // erf(x)/r -> (2/sqrt(pi)) / (sqrt(2) sigma) (1 - x^2/3)
            (2.0 / PI.sqrt()) / (SQRT_2 * sigma) * (1.0 - x * x / 3.0)
        } else {
            libm::erf(x) / r
        }
    } else {
        1.0 / r
    }
}

/// Gaussian-windowed real-space image sum (see module docs), window radius `w`.
fn phi_windowed(cell: &Cell, d: [f64; 3], sigma: f64, w: f64) -> f64 {
    let a = cell.lattice_columns_bohr();
    let b = cell.reciprocal_columns_inverse_bohr();
    let omega = cell.volume_bohr3();
    let rmax = 9.5 * w;
    let fd = to_frac(cell, d);
    let range = |j: usize| {
        let bn = (0..3).map(|c| b[c][j] * b[c][j]).sum::<f64>().sqrt();
        let h = bn * rmax / TAU;
        (
            (fd[j] - h).floor() as i64 - 1,
            (fd[j] + h).ceil() as i64 + 1,
        )
    };
    let (l0, h0) = range(0);
    let (l1, h1) = range(1);
    let (l2, h2) = range(2);
    let inv2w2 = 1.0 / (2.0 * w * w);
    let rmax2 = rmax * rmax;
    let mut acc = Sum::default();
    for n0 in l0..=h0 {
        for n1 in l1..=h1 {
            for n2 in l2..=h2 {
                let n = [n0 as f64, n1 as f64, n2 as f64];
                let x: [f64; 3] =
                    std::array::from_fn(|c| d[c] - (0..3).map(|j| a[c][j] * n[j]).sum::<f64>());
                let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                if r2 > rmax2 {
                    continue;
                }
                let r = r2.sqrt();
                assert!(
                    sigma > 0.0 || r > 1e-8,
                    "oracle: point charge evaluated at its own site"
                );
                acc.add(phi_isolated(r, sigma) * (-r2 * inv2w2).exp());
            }
        }
    }
    acc.add(-(4.0 * PI / omega) * w * w * w / (w * w + sigma * sigma).sqrt());
    acc.get()
}

/// Neville extrapolation to `h = 0` of samples `(h_k, f_k)`.
fn neville_at_zero(h: &[f64], f: &[f64]) -> f64 {
    let n = h.len();
    let mut p = f.to_vec();
    for m in 1..n {
        for i in 0..n - m {
            p[i] = (h[i + m] * p[i] - h[i] * p[i + 1]) / (h[i + m] - h[i]);
        }
    }
    p[0]
}

/// Window radii ladder in Bohr (cell edge ~9 Bohr).
const WINDOWS: [f64; 6] = [
    12.0,
    16.970_562_748_477_14,
    24.0,
    33.941_125_496_954_28,
    48.0,
    67.882_250_993_908_56,
];

/// Window ladder scaled to the cell: the smallest window must make the leakage of the
/// G = 0 term onto the shortest reciprocal vector, exp(-W^2 G_min^2 / 2), negligible, so
/// it is scaled by the longest lattice vector (12 Bohr for the ~9.8 Bohr skew cell).
fn windows_for(cell: &Cell) -> Vec<f64> {
    let a = cell.lattice_columns_bohr();
    let lmax = (0..3)
        .map(|j| (0..3).map(|c| a[c][j] * a[c][j]).sum::<f64>().sqrt())
        .fold(0.0, f64::max);
    let scale = (lmax / 9.8).max(1.0);
    WINDOWS.iter().map(|w| w * scale).collect()
}

/// Raw windowed values at each window radius plus the extrapolated zero-mean periodic potential.
fn phi_periodic_ladder(cell: &Cell, d: [f64; 3], sigma: f64) -> (Vec<f64>, f64) {
    let windows = windows_for(cell);
    let raw: Vec<f64> = windows
        .iter()
        .map(|&w| phi_windowed(cell, d, sigma, w))
        .collect();
    let h: Vec<f64> = windows.iter().map(|w| 1.0 / (w * w)).collect();
    let ext = neville_at_zero(&h, &raw);
    (raw, ext)
}

fn phi_periodic(cell: &Cell, d: [f64; 3], sigma: f64) -> f64 {
    phi_periodic_ladder(cell, d, sigma).1
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn qm_ions() -> Vec<Ion> {
    vec![
        Ion {
            charge: 4.0,
            fractional_position: [0.11, 0.23, 0.07],
        },
        Ion {
            charge: 1.0,
            fractional_position: [0.62, 0.18, 0.41],
        },
        Ion {
            charge: 6.0,
            fractional_position: [0.33, 0.71, 0.86],
        },
    ]
}

/// MM sites with mixed point and Gaussian charges; net charge `-0.5 e`.
fn mm_sites_charged() -> Vec<MmCharge> {
    vec![
        MmCharge {
            charge_e: 0.8,
            fractional_position: [0.47, 0.52, 0.19],
            sigma_bohr: 0.0,
        },
        MmCharge {
            charge_e: -0.5,
            fractional_position: [0.81, 0.63, 0.72],
            sigma_bohr: 0.45,
        },
        MmCharge {
            charge_e: 0.3,
            fractional_position: [0.05, 0.91, 0.55],
            sigma_bohr: 0.9,
        },
        MmCharge {
            charge_e: -1.1,
            fractional_position: [0.27, 0.36, 0.63],
            sigma_bohr: 1.3,
        },
    ]
}

fn mm_sites_neutral() -> Vec<MmCharge> {
    let mut s = mm_sites_charged();
    let total: f64 = s.iter().map(|m| m.charge_e).sum();
    s[3].charge_e -= total;
    assert!(s.iter().map(|m| m.charge_e).sum::<f64>().abs() < 1e-15);
    s
}

fn alpha_sm(cell: &Cell, mm: &[MmCharge]) -> f64 {
    (2.0 * PI / cell.volume_bohr3())
        * mm.iter()
            .map(|m| m.charge_e * m.sigma_bohr * m.sigma_bohr)
            .sum::<f64>()
}

fn code_energy(cell: &Cell, ions: &[Ion], mm: &[MmCharge], eta: Option<f64>) -> f64 {
    ewald_qm_mm(cell, ions, mm, eta, 1e-14).unwrap().energy_ha
}

// ---------------------------------------------------------------------------
// Pillar 1: periodic electrostatic embedding, QM-ion -- MM cross term
// ---------------------------------------------------------------------------

/// Oracle: windowed image sum per (ion, site) pair; neutral and charged MM sets; default
/// and explicit Ewald eta. Reports raw convergence in the window radius.
#[test]
fn ewald_cross_energy_matches_real_space_image_sum() {
    let cell = skew_cell();
    let ions = qm_ions();
    let base = mm_sites_charged();

    // Pair potentials Phi_sigma_a(R_I - R_a) are charge independent; compute once.
    let mut pair_raw = vec![vec![Vec::new(); base.len()]; ions.len()];
    let mut pair_ext = vec![vec![0.0; base.len()]; ions.len()];
    for (i, ion) in ions.iter().enumerate() {
        for (a, site) in base.iter().enumerate() {
            let d = sub(
                to_cart(&cell, ion.fractional_position),
                to_cart(&cell, site.fractional_position),
            );
            let (raw, ext) = phi_periodic_ladder(&cell, d, site.sigma_bohr);
            pair_raw[i][a] = raw;
            pair_ext[i][a] = ext;
        }
    }

    for (label, mm) in [("charged", base.clone()), ("neutral", mm_sites_neutral())] {
        let q_ion: f64 = ions.iter().map(|i| i.charge).sum();
        let alpha = alpha_sm(&cell, &mm);
        let assemble = |phi: &dyn Fn(usize, usize) -> f64| -> f64 {
            let mut e = 0.0;
            for (i, ion) in ions.iter().enumerate() {
                for (a, site) in mm.iter().enumerate() {
                    e += ion.charge * site.charge_e * phi(i, a);
                }
            }
            e - q_ion * alpha
        };
        let e_ref = assemble(&|i, a| pair_ext[i][a]);
        let e_code = code_energy(&cell, &ions, &mm, None);
        let mut prev = f64::INFINITY;
        for (k, w) in windows_for(&cell).iter().enumerate() {
            let e_w = assemble(&|i, a| pair_raw[i][a][k]);
            let err = (e_w - e_code).abs();
            eprintln!("[{label}] W = {w:7.3} Bohr  |E_W - E_code| = {err:.3e} Ha");
            assert!(
                err < prev,
                "{label}: raw image-sum error must decrease with W"
            );
            prev = err;
        }
        let diff = (e_ref - e_code).abs();
        eprintln!(
            "[{label}] E_code = {e_code:.15} Ha, E_ref(extrapolated) = {e_ref:.15} Ha, |diff| = {diff:.3e}"
        );
        assert!(
            diff < 1e-11,
            "{label}: Ewald cross energy {e_code} vs image-sum oracle {e_ref} (diff {diff:e})"
        );

        // Explicit eta values: the G=0 background term must make the sum eta independent
        // for charged sets too.
        for eta in [0.2, 0.45, 0.9, 1.6] {
            let e = code_energy(&cell, &ions, &mm, Some(eta));
            let d = (e - e_code).abs();
            eprintln!("[{label}] eta = {eta}: |E(eta) - E(auto)| = {d:.3e}");
            assert!(d < 1e-11, "{label}: eta = {eta} changes energy by {d:e}");
        }
    }
}

/// Generality: elongated, skewed slab-like cell (c/a ~ 4) and a wide Gaussian site
/// (sigma = 2.5 Bohr, wider than 1/(sqrt 2 eta) at the automatic eta), charged sets.
#[test]
fn ewald_cross_energy_elongated_cell_and_wide_gaussian() {
    let cell =
        Cell::from_user_rows_bohr([[6.5, 0.0, 0.0], [-1.9, 6.8, 0.0], [0.6, -1.1, 27.0]]).unwrap();
    let ions = vec![
        Ion {
            charge: 5.0,
            fractional_position: [0.1, 0.2, 0.05],
        },
        Ion {
            charge: 2.0,
            fractional_position: [0.6, 0.4, 0.12],
        },
    ];
    let mm = vec![
        MmCharge {
            charge_e: -0.9,
            fractional_position: [0.3, 0.7, 0.55],
            sigma_bohr: 2.5,
        },
        MmCharge {
            charge_e: 0.35,
            fractional_position: [0.8, 0.1, 0.81],
            sigma_bohr: 0.0,
        },
        MmCharge {
            charge_e: 0.2,
            fractional_position: [0.45, 0.25, 0.3],
            sigma_bohr: 0.6,
        },
    ];
    let q_ion: f64 = ions.iter().map(|i| i.charge).sum();
    let mut e_ref = -q_ion * alpha_sm(&cell, &mm);
    for ion in &ions {
        for site in &mm {
            let d = sub(
                to_cart(&cell, ion.fractional_position),
                to_cart(&cell, site.fractional_position),
            );
            e_ref += ion.charge * site.charge_e * phi_periodic(&cell, d, site.sigma_bohr);
        }
    }
    let e_code = code_energy(&cell, &ions, &mm, None);
    eprintln!(
        "elongated: E_code = {e_code:.15}, oracle = {e_ref:.15}, diff = {:.3e}",
        (e_code - e_ref).abs()
    );
    assert!((e_code - e_ref).abs() < 1e-10);
    for eta in [0.15, 0.6, 1.2] {
        assert!((code_energy(&cell, &ions, &mm, Some(eta)) - e_code).abs() < 1e-11);
    }
}

/// Point-charge limit sigma -> 0 and the sigma invariance outside MM cores.
///
/// Physics: Phi_sigma(d) - 2 pi sigma^2/Omega = Phi_0(d) - sum_L erfc(|d+L|/(sqrt 2 sigma))/|d+L|,
/// so the cross energy differs from the point-charge value only by the short-range
/// core overlap term, which vanishes as sigma -> 0.
#[test]
fn ewald_cross_point_charge_limit_and_core_overlap() {
    let cell = skew_cell();
    let ions = vec![Ion {
        charge: 3.0,
        fractional_position: [0.2, 0.3, 0.4],
    }];
    // One site 0.9 Bohr from the ion and one far away.
    let r_ion = to_cart(&cell, ions[0].fractional_position);
    let near = to_frac(
        &cell,
        [r_ion[0] + 0.5, r_ion[1] - 0.6, r_ion[2] + 0.4472135955],
    );
    let dist_near = norm(sub(to_cart(&cell, near), r_ion));
    let make = |sigma: f64| {
        vec![
            MmCharge {
                charge_e: -0.7,
                fractional_position: near,
                sigma_bohr: sigma,
            },
            MmCharge {
                charge_e: 0.4,
                fractional_position: [0.7, 0.8, 0.9],
                sigma_bohr: sigma,
            },
        ]
    };
    let e0 = code_energy(&cell, &ions, &make(0.0), None);
    // Oracle for sigma = 0 at the same geometry.
    let mut e0_ref = 0.0;
    for s in make(0.0) {
        let d = sub(r_ion, to_cart(&cell, s.fractional_position));
        e0_ref += 3.0 * s.charge_e * phi_periodic(&cell, d, 0.0);
    }
    eprintln!("point limit: E_code(0) = {e0:.15}, oracle = {e0_ref:.15}");
    assert!((e0 - e0_ref).abs() < 1e-10);

    let mut last = f64::INFINITY;
    for sigma in [0.4, 0.3, 0.2, 0.1, 0.03, 1e-3] {
        let e = code_energy(&cell, &ions, &make(sigma), None);
        // Expected core-overlap correction: only the nearest image of the near site matters
        // (others are > 8 Bohr away, erfc(8/(sqrt2*0.4)) ~ 1e-70).
        let overlap = -3.0 * -0.7 * libm::erfc(dist_near / (SQRT_2 * sigma)) / dist_near;
        let pred = e0 + overlap;
        let resid = (e - pred).abs();
        eprintln!(
            "sigma = {sigma:6.3}: E - E(0) = {:+.6e}, predicted overlap {overlap:+.6e}, residual {resid:.2e}",
            e - e0
        );
        assert!(resid < 1e-11, "sigma = {sigma}: residual {resid:e}");
        assert!((e - e0).abs() <= last + 1e-15);
        last = (e - e0).abs();
    }
    assert!(last < 1e-12, "sigma -> 0 must recover point charges");
}

fn fd_force_ion(cell: &Cell, ions: &[Ion], mm: &[MmCharge], i: usize, axis: usize) -> f64 {
    let h = 2e-3;
    let e_at = |s: f64| {
        let mut ions2 = ions.to_vec();
        let mut r = to_cart(cell, ions2[i].fractional_position);
        r[axis] += s;
        ions2[i].fractional_position = to_frac(cell, r);
        code_energy(cell, &ions2, mm, None)
    };
    -(e_at(-2.0 * h) - 8.0 * e_at(-h) + 8.0 * e_at(h) - e_at(2.0 * h)) / (12.0 * h)
}

fn fd_force_site(cell: &Cell, ions: &[Ion], mm: &[MmCharge], a: usize, axis: usize) -> f64 {
    let h = 2e-3;
    let e_at = |s: f64| {
        let mut mm2 = mm.to_vec();
        let mut r = to_cart(cell, mm2[a].fractional_position);
        r[axis] += s;
        mm2[a].fractional_position = to_frac(cell, r);
        code_energy(cell, ions, &mm2, None)
    };
    -(e_at(-2.0 * h) - 8.0 * e_at(-h) + 8.0 * e_at(h) - e_at(2.0 * h)) / (12.0 * h)
}

/// Forces = -dE/dR (finite differences of the oracle-validated energy), Newton's third law,
/// invariance under a uniform translation, bilinearity (MM-MM and QM-QM excluded).
#[test]
fn ewald_cross_forces_newton_translation_and_exclusion() {
    let cell = skew_cell();
    let ions = qm_ions();
    let mm = mm_sites_charged();
    let res = ewald_qm_mm(&cell, &ions, &mm, None, 1e-14).unwrap();

    let mut max_fd = 0.0_f64;
    for i in 0..ions.len() {
        for axis in 0..3 {
            let fd = fd_force_ion(&cell, &ions, &mm, i, axis);
            max_fd = max_fd.max((fd - res.qm_forces_ha_bohr[i][axis]).abs());
        }
    }
    for a in 0..mm.len() {
        for axis in 0..3 {
            let fd = fd_force_site(&cell, &ions, &mm, a, axis);
            max_fd = max_fd.max((fd - res.mm_forces_ha_bohr[a][axis]).abs());
        }
    }
    eprintln!("max |F_analytic - F_FD| = {max_fd:.3e} Ha/Bohr");
    assert!(max_fd < 1e-8, "analytic cross forces vs FD: {max_fd:e}");

    // Newton's third law of the cross term.
    let mut tot = [0.0; 3];
    let mut scale = 0.0_f64;
    for f in res.qm_forces_ha_bohr.iter().chain(&res.mm_forces_ha_bohr) {
        for c in 0..3 {
            tot[c] += f[c];
            scale = scale.max(f[c].abs());
        }
    }
    eprintln!(
        "Newton: |sum F| = {:.3e} (max |F| = {scale:.3e})",
        norm(tot)
    );
    assert!(norm(tot) < 1e-12 * scale.max(1.0));

    // Uniform translation of every QM ion and MM site (arbitrary, incl. wrap).
    let t = [0.373, -0.811, 1.29];
    let shift = |f: [f64; 3]| [f[0] + t[0], f[1] + t[1], f[2] + t[2]];
    let ions_t: Vec<Ion> = ions
        .iter()
        .map(|i| Ion {
            charge: i.charge,
            fractional_position: shift(i.fractional_position),
        })
        .collect();
    let mm_t: Vec<MmCharge> = mm
        .iter()
        .map(|m| MmCharge {
            fractional_position: shift(m.fractional_position),
            ..*m
        })
        .collect();
    let res_t = ewald_qm_mm(&cell, &ions_t, &mm_t, None, 1e-14).unwrap();
    let de = (res_t.energy_ha - res.energy_ha).abs();
    let mut df = 0.0_f64;
    for (x, y) in res_t
        .qm_forces_ha_bohr
        .iter()
        .chain(&res_t.mm_forces_ha_bohr)
        .zip(res.qm_forces_ha_bohr.iter().chain(&res.mm_forces_ha_bohr))
    {
        for c in 0..3 {
            df = df.max((x[c] - y[c]).abs());
        }
    }
    eprintln!("translation: dE = {de:.3e} Ha, max dF = {df:.3e} Ha/Bohr");
    assert!(de < 1e-12 && df < 1e-11);

    // Bilinearity in the MM set: no MM-MM term. Splitting the MM set or doubling charges
    // must be exactly additive / linear (an MM-MM term would be quadratic in q).
    let (left, right) = mm.split_at(2);
    let e_all = res.energy_ha;
    let e_split = code_energy(&cell, &ions, left, None) + code_energy(&cell, &ions, right, None);
    let doubled: Vec<MmCharge> = mm
        .iter()
        .map(|m| MmCharge {
            charge_e: 2.0 * m.charge_e,
            ..*m
        })
        .collect();
    let e_double = code_energy(&cell, &ions, &doubled, None);
    eprintln!(
        "MM bilinearity: |E(A+B) - E(A) - E(B)| = {:.3e}, |E(2q) - 2E(q)| = {:.3e}",
        (e_all - e_split).abs(),
        (e_double - 2.0 * e_all).abs()
    );
    assert!((e_all - e_split).abs() < 1e-11);
    assert!((e_double - 2.0 * e_all).abs() < 1e-11);
    // QM side likewise.
    let e_qm_split =
        code_energy(&cell, &ions[..1], &mm, None) + code_energy(&cell, &ions[1..], &mm, None);
    assert!((e_all - e_qm_split).abs() < 1e-11);
    // No QM ions: zero energy and zero MM forces (MM-MM strictly excluded).
    let empty = ewald_qm_mm(&cell, &[], &mm, None, 1e-14).unwrap();
    assert_eq!(empty.energy_ha, 0.0);
    assert!(empty.mm_forces_ha_bohr.iter().flatten().all(|&v| v == 0.0));
}

// ---------------------------------------------------------------------------
// Electron side of pillar 1: V_MM on the density grid and F_a^{el-MM}
// ---------------------------------------------------------------------------

struct GridSetup {
    cell: Cell,
    dims: [usize; 3],
    density: PlaneWaveBasis,
}

fn grid_setup() -> GridSetup {
    let cell = skew_cell();
    let basis = PlaneWaveBasis::new(&cell, Hartree(10.0)).unwrap();
    let density = basis.density_basis(&cell).unwrap();
    let dims = FftGridSpec::new(&basis, &density, None).unwrap().dims();
    GridSetup {
        cell,
        dims,
        density,
    }
}

fn grid_frac(dims: [usize; 3], idx: usize) -> [f64; 3] {
    let i = idx / (dims[1] * dims[2]);
    let j = (idx / dims[2]) % dims[1];
    let k = idx % dims[2];
    [
        i as f64 / dims[0] as f64,
        j as f64 / dims[1] as f64,
        k as f64 / dims[2] as f64,
    ]
}

fn prepare_sites(g: &GridSetup, ions: &[Ion], mm: &[MmCharge]) -> PreparedEmbedding {
    let cfg = EmbeddingConfig {
        mm_charges: mm.to_vec(),
        ..EmbeddingConfig::default()
    };
    embedding::prepare(&g.cell, g.dims, &g.density, ions, &cfg).unwrap()
}

/// Smeared MM sites wide enough that the density-sphere truncation is below 1e-13:
/// compare the electron potential energy on the grid with the real-space oracle.
#[test]
fn electron_mm_potential_on_grid_matches_image_sum_and_g0_convention() {
    let g = grid_setup();
    eprintln!("dims = {:?}", g.dims);
    let mm = vec![
        MmCharge {
            charge_e: 0.9,
            fractional_position: [0.3, 0.2, 0.6],
            sigma_bohr: 1.0,
        },
        MmCharge {
            charge_e: -0.4,
            fractional_position: [0.75, 0.55, 0.15],
            sigma_bohr: 1.25,
        },
    ];
    let alpha = alpha_sm(&g.cell, &mm);
    let prep = prepare_sites(&g, &qm_ions(), &mm);
    let n_tot = g.dims.iter().product::<usize>();

    // G = 0 convention: the grid mean of the electron potential is +alpha_sm.
    let mean = prep.v_mm_es_full.iter().sum::<f64>() / n_tot as f64;
    eprintln!("mean(V_MM) = {mean:.15e}, alpha_sm = {alpha:.15e}");
    assert!((mean - alpha).abs() < 1e-13);
    assert!((prep.alpha_mm_sm_ha - alpha).abs() < 1e-15);

    let mut max_err = 0.0_f64;
    for idx in (0..n_tot).step_by(n_tot / 9 + 7) {
        let r = to_cart(&g.cell, grid_frac(g.dims, idx));
        let mut phi = 0.0;
        for s in &mm {
            phi += s.charge_e
                * phi_periodic(
                    &g.cell,
                    sub(r, to_cart(&g.cell, s.fractional_position)),
                    s.sigma_bohr,
                );
        }
        let v_ref = -(phi - alpha);
        let err = (prep.v_mm_es_full[idx] - v_ref).abs();
        max_err = max_err.max(err);
    }
    eprintln!("max |V_MM(grid) - V_oracle| = {max_err:.3e} Ha");
    assert!(max_err < 1e-10);
}

/// Analytic periodic Gaussian electron blobs: n(r) sampled on the grid by a real-space
/// image sum; n(G) analytic. F_a^{el-MM} must equal -d/dR_a of
/// E_el = dV sum_r n(r) V_MM(r) built from `prepare` at displaced MM positions.
#[test]
fn mm_electronic_forces_match_fd_of_grid_energy() {
    let g = grid_setup();
    let omega = g.cell.volume_bohr3();
    let blobs = [([0.4, 0.45, 0.5], 2.0, 0.9), ([0.85, 0.1, 0.3], 1.0, 1.1)];
    let n_tot = g.dims.iter().product::<usize>();
    // n(r) on the grid from images.
    let mut n_r = vec![0.0; n_tot];
    for (idx, v) in n_r.iter_mut().enumerate() {
        let f = grid_frac(g.dims, idx);
        for (c, ne, s) in blobs {
            let norm_c = ne / (TAU * s * s).powf(1.5);
            for n0 in -2..=2 {
                for n1 in -2..=2 {
                    for n2 in -2..=2 {
                        let df = [
                            f[0] - c[0] - n0 as f64,
                            f[1] - c[1] - n1 as f64,
                            f[2] - c[2] - n2 as f64,
                        ];
                        let x = to_cart(&g.cell, df);
                        let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                        *v += norm_c * (-r2 / (2.0 * s * s)).exp();
                    }
                }
            }
        }
    }
    let dv = omega / n_tot as f64;
    let n_e: f64 = n_r.iter().sum::<f64>() * dv;
    assert!((n_e - 3.0).abs() < 1e-10, "blob normalization {n_e}");
    // n(G) in density-basis order (1/N forward normalization ~ (1/Omega) int n e^{-iGr}).
    let n_g: Vec<Complex64> = g
        .density
        .vectors()
        .iter()
        .map(|gv| {
            let mut z = Complex64::default();
            for (c, ne, s) in blobs {
                let phase = -TAU
                    * (gv.miller[0] as f64 * c[0]
                        + gv.miller[1] as f64 * c[1]
                        + gv.miller[2] as f64 * c[2]);
                z += Complex64::from_polar(
                    ne / omega * (-0.5 * s * s * gv.norm_squared).exp(),
                    phase,
                );
            }
            z
        })
        .collect();

    let mm = vec![
        MmCharge {
            charge_e: -0.8,
            fractional_position: [0.1, 0.6, 0.8],
            sigma_bohr: 0.0,
        },
        MmCharge {
            charge_e: 0.5,
            fractional_position: [0.55, 0.35, 0.65],
            sigma_bohr: 0.7,
        },
    ];
    let f_code = mm_electronic_forces(&g.cell, g.dims, &g.density, &n_g, &mm).unwrap();
    let e_el = |mm2: &[MmCharge]| {
        let p = prepare_sites(&g, &[], mm2);
        let mut s = Sum::default();
        for (n, v) in n_r.iter().zip(&p.v_mm_es_full) {
            s.add(n * v);
        }
        s.get() * dv
    };
    let h = 2e-3;
    let mut max_err = 0.0_f64;
    for a in 0..mm.len() {
        for axis in 0..3 {
            let at = |s: f64| {
                let mut m2 = mm.clone();
                let mut r = to_cart(&g.cell, m2[a].fractional_position);
                r[axis] += s;
                m2[a].fractional_position = to_frac(&g.cell, r);
                e_el(&m2)
            };
            let fd = -(at(-2.0 * h) - 8.0 * at(-h) + 8.0 * at(h) - at(2.0 * h)) / (12.0 * h);
            let err = (fd - f_code[a][axis]).abs();
            eprintln!(
                "site {a} axis {axis}: F_code = {:+.12e}, F_FD = {fd:+.12e}",
                f_code[a][axis]
            );
            max_err = max_err.max(err);
        }
    }
    eprintln!("max |F_el-MM - F_FD| = {max_err:.3e} Ha/Bohr");
    assert!(max_err < 1e-8);
}

// ---------------------------------------------------------------------------
// Pillar 2: DFT-CES grid coupling
// ---------------------------------------------------------------------------

/// Periodic Gaussian charge density sampled on the grid (image sum, |n| <= 2 shells).
fn gaussian_rho_on_grid(cell: &Cell, dims: [usize; 3], blobs: &[([f64; 3], f64, f64)]) -> Vec<f64> {
    let n_tot = dims.iter().product::<usize>();
    let mut out = vec![0.0; n_tot];
    for (idx, v) in out.iter_mut().enumerate() {
        let f = grid_frac(dims, idx);
        for &(c, q, s) in blobs {
            let norm_c = q / (TAU * s * s).powf(1.5);
            let df0 = [
                (f[0] - c[0]).rem_euclid(1.0),
                (f[1] - c[1]).rem_euclid(1.0),
                (f[2] - c[2]).rem_euclid(1.0),
            ];
            for n0 in -2..=1 {
                for n1 in -2..=1 {
                    for n2 in -2..=1 {
                        let x = to_cart(
                            cell,
                            [df0[0] + n0 as f64, df0[1] + n1 as f64, df0[2] + n2 as f64],
                        );
                        let r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                        *v += norm_c * (-r2 / (2.0 * s * s)).exp();
                    }
                }
            }
        }
    }
    out
}

fn ces_dims() -> [usize; 3] {
    [36, 36, 40]
}

fn prepare_ces(
    cell: &Cell,
    dims: [usize; 3],
    ions: &[Ion],
    rho: Vec<f64>,
    pauli: Option<Vec<f64>>,
) -> PreparedEmbedding {
    // The density basis is unused by the grid path; any basis that fits the grid works.
    let density = PlaneWaveBasis::new(cell, Hartree(20.0)).unwrap();
    let cfg = EmbeddingConfig {
        ces_grid: Some(CesGridInput {
            dims,
            rho_mm_e_per_bohr3: rho,
            v_pauli_ha: pauli,
        }),
        ..EmbeddingConfig::default()
    };
    embedding::prepare(cell, dims, &density, ions, &cfg).unwrap()
}

const CES_BLOBS: [([f64; 3], f64, f64); 2] =
    [([0.35, 0.4, 0.55], 0.8, 0.7), ([0.8, 0.75, 0.2], -0.3, 0.9)];

/// Spectral Poisson solve of an analytic periodic Gaussian rho_MM vs the real-space oracle;
/// zero mode (constant shifts of rho_MM are invisible); V_Pauli passes through with its mean;
/// QM-ion energy at off-grid positions vs the oracle; QM-ion forces vs FD of the energy.
#[test]
fn ces_grid_poisson_zero_mode_ion_energy_and_forces() {
    let cell = skew_cell();
    let dims = ces_dims();
    let n_tot = dims.iter().product::<usize>();
    let rho = gaussian_rho_on_grid(&cell, dims, &CES_BLOBS);
    let ions = qm_ions();
    let prep = prepare_ces(&cell, dims, &ions, rho.clone(), None);

    // (a) Potential on the grid.
    let mut max_err = 0.0_f64;
    for idx in (0..n_tot).step_by(n_tot / 11 + 5) {
        let r = to_cart(&cell, grid_frac(dims, idx));
        let phi: f64 = CES_BLOBS
            .iter()
            .map(|&(c, q, s)| q * phi_periodic(&cell, sub(r, to_cart(&cell, c)), s))
            .sum();
        max_err = max_err.max((-prep.v_mm_es_full[idx] - phi).abs());
    }
    eprintln!("CES: max |phi_grid - phi_oracle| = {max_err:.3e} Ha/e");
    assert!(max_err < 1e-10);

    // (b) Zero mode.
    let mean = prep.v_mm_es_full.iter().sum::<f64>() / n_tot as f64;
    eprintln!("CES: mean(phi) = {mean:.3e}");
    assert!(mean.abs() < 1e-13);
    let shifted: Vec<f64> = rho.iter().map(|r| r + 0.0123).collect();
    let prep_s = prepare_ces(&cell, dims, &ions, shifted, None);
    let dmax = prep_s
        .v_mm_es_full
        .iter()
        .zip(&prep.v_mm_es_full)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!("CES: max dV under rho -> rho + const = {dmax:.3e}");
    assert!(dmax < 1e-12);
    assert!((prep_s.ion_mm_ha - prep.ion_mm_ha).abs() < 1e-12);

    // (c) V_Pauli passthrough including its mean.
    let pauli: Vec<f64> = (0..n_tot)
        .map(|idx| {
            let f = grid_frac(dims, idx);
            0.05 + 0.02 * (TAU * f[0]).cos() - 0.01 * (TAU * (f[1] + 2.0 * f[2])).sin()
        })
        .collect();
    let prep_p = prepare_ces(&cell, dims, &ions, rho.clone(), Some(pauli.clone()));
    let dp = prep_p
        .v_ext_full
        .iter()
        .zip(prep_p.v_mm_es_full.iter().zip(&pauli))
        .map(|(e, (v, p))| (e - v - p).abs())
        .fold(0.0, f64::max);
    assert!(dp < 1e-15, "v_ext = v_es + v_pauli: {dp:e}");

    // (d) Ion energy at off-grid positions.
    let e_ref: f64 = ions
        .iter()
        .map(|ion| {
            let r = to_cart(&cell, ion.fractional_position);
            ion.charge
                * CES_BLOBS
                    .iter()
                    .map(|&(c, q, s)| q * phi_periodic(&cell, sub(r, to_cart(&cell, c)), s))
                    .sum::<f64>()
        })
        .sum();
    eprintln!(
        "CES: E_ion-MM code = {:.15}, oracle = {e_ref:.15}, diff = {:.3e}",
        prep.ion_mm_ha,
        (prep.ion_mm_ha - e_ref).abs()
    );
    assert!((prep.ion_mm_ha - e_ref).abs() < 1e-10);

    // (e) Forces vs FD of the ion energy.
    let h = 2e-3;
    let mut max_ferr = 0.0_f64;
    for i in 0..ions.len() {
        for axis in 0..3 {
            let at = |s: f64| {
                let mut ions2 = ions.clone();
                let mut r = to_cart(&cell, ions2[i].fractional_position);
                r[axis] += s;
                ions2[i].fractional_position = to_frac(&cell, r);
                prepare_ces(&cell, dims, &ions2, rho.clone(), None).ion_mm_ha
            };
            let fd = -(at(-2.0 * h) - 8.0 * at(-h) + 8.0 * at(h) - at(2.0 * h)) / (12.0 * h);
            max_ferr = max_ferr.max((fd - prep.qm_ion_forces_ha_bohr[i][axis]).abs());
        }
    }
    eprintln!("CES: max |F_ion - F_FD| = {max_ferr:.3e} Ha/Bohr");
    assert!(max_ferr < 1e-8);
}

/// The same Gaussian MM charge supplied as a smeared site and as a CES grid must produce the
/// same electric field; the potentials may differ only by a uniform constant c, and that
/// constant must cancel for a neutral QM system: dE_ion + Q_ion * c = 0 (gauge consistency).
#[test]
fn site_and_grid_routes_agree_up_to_a_gauge_constant() {
    let g = grid_setup();
    let (c, q, s) = ([0.42, 0.37, 0.61], 0.65, 1.0);
    let ions = qm_ions();
    let q_ion: f64 = ions.iter().map(|i| i.charge).sum();
    let site = vec![MmCharge {
        charge_e: q,
        fractional_position: c,
        sigma_bohr: s,
    }];
    let p_site = prepare_sites(&g, &ions, &site);
    let rho = gaussian_rho_on_grid(&g.cell, g.dims, &[(c, q, s)]);
    let cfg = EmbeddingConfig {
        ces_grid: Some(CesGridInput {
            dims: g.dims,
            rho_mm_e_per_bohr3: rho,
            v_pauli_ha: None,
        }),
        ..EmbeddingConfig::default()
    };
    let p_grid = embedding::prepare(&g.cell, g.dims, &g.density, &ions, &cfg).unwrap();
    let n_tot = g.dims.iter().product::<usize>();
    let diffs: Vec<f64> = p_site
        .v_mm_es_full
        .iter()
        .zip(&p_grid.v_mm_es_full)
        .map(|(a, b)| a - b)
        .collect();
    let cst = diffs.iter().sum::<f64>() / n_tot as f64;
    let spread = diffs.iter().map(|d| (d - cst).abs()).fold(0.0, f64::max);
    let de_ion = p_site.ion_mm_ha - p_grid.ion_mm_ha;
    eprintln!(
        "site - grid electron potential: constant c = {cst:.6e} Ha (alpha_sm = {:.6e}), spread {spread:.3e}; dE_ion = {de_ion:.6e}, dE_ion + Q_ion c = {:.3e}",
        alpha_sm(&g.cell, &site),
        de_ion + q_ion * cst
    );
    assert!(
        spread < 1e-10,
        "field mismatch between site and grid routes"
    );
    assert!(
        (de_ion + q_ion * cst).abs() < 1e-9,
        "gauge constant does not cancel"
    );
    let mut max_df = 0.0_f64;
    for (a, b) in p_site
        .qm_ion_forces_ha_bohr
        .iter()
        .zip(&p_grid.qm_ion_forces_ha_bohr)
    {
        for k in 0..3 {
            max_df = max_df.max((a[k] - b[k]).abs());
        }
    }
    eprintln!("site vs grid QM-ion forces: max diff {max_df:.3e}");
    assert!(max_df < 1e-9);
}
