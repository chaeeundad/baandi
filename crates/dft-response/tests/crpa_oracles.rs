//! R4C-ORACLE level 1 (internal and analytic oracles, no external code) for
//! the R4B-CRPA slice 1 core (ADR 0062):
//! A. Gaussian-lattice bare V: synthetic lattice of normalized Gaussians
//!    `g = (pi s^2)^(-3/4) exp(-r^2 / (2 s^2))` (neighbour overlap and
//!    plane-wave tail asserted below 1e-14), exact on-site `V = sqrt(2/pi)/s`.
//!    `WannierPairs` from analytic Bloch coefficients equals the analytic
//!    `M(q+G) = exp(-|q+G|^2 s^2 / 4) exp(-i (q+G).tau)` (1e-10); the q-mesh
//!    series 2^3 .. 8^3 through `contract_finite` / `contract_optical`:
//!    madelung within 1 meV at 8^3 and the error decreasing over the last
//!    three meshes, for a cubic, an fcc and a skewed cell; mini-bz and
//!    sphere reported (mini-bz converges as N_q^(-1/3), ADR 0062).
//! B. Gaussian d shell (`r^2 exp(-r^2/(2 s^2)) Y_2m`): Kanamori U, U', J and
//!    UU, JJ of the bare tensor (pair densities by the pair FFT) against the
//!    independent script `scripts/oracles/gto_slater.py` (radial Slater
//!    integrals and its own Gaunt algebra): release, within 1 meV at 8^3.
//! E. Single-pole screened model: `U^q` of `contract_finite` (Cholesky)
//!    against `scripts/oracles/single_pole_screening.py` (Sherman-Morrison
//!    closed form and a dense solve), 1e-10 relative.
//!
//! Fast gate: `cargo test -p dft-response --test crpa_oracles -- --nocapture`
//! Release (B up to 8^3, A at 10^3):
//! `cargo test --release -p dft-response --test crpa_oracles -- --ignored --nocapture`
use dft_basis::PlaneWaveBasis;
use dft_geometry::Cell;
use dft_numerics::linalg::ComplexMatrix;
use dft_response::{
    chi0::Accumulator,
    coulomb::{MeshCell, Q0Scheme},
    crpa::{
        FiniteQ, OpticalQ, WannierPairs, contract_finite, contract_optical, element, reductions,
    },
    pair::PairFft,
    transitions::KOrbitals,
};
use dft_units::{EnergyUnit, Hartree, from_hartree};
use num_complex::Complex64 as C;
use std::f64::consts::PI;
use std::path::Path;
use std::process::Command;

fn ev(x: f64) -> f64 {
    from_hartree(x, EnergyUnit::ElectronVolt)
}

fn mesh_points(n: [usize; 3]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for l in 0..n[2] {
                out.push([
                    i as f64 / n[0] as f64,
                    j as f64 / n[1] as f64,
                    l as f64 / n[2] as f64,
                ]);
            }
        }
    }
    out
}

/// Shortest nonzero lattice vector (Bohr).
fn shortest(cell: &Cell) -> f64 {
    let cols = cell.lattice_columns_bohr();
    let mut best = f64::INFINITY;
    for a in -2..=2_i32 {
        for b in -2..=2_i32 {
            for c in -2..=2_i32 {
                if (a, b, c) == (0, 0, 0) {
                    continue;
                }
                let v: f64 = (0..3)
                    .map(|i| {
                        (cols[i][0] * a as f64 + cols[i][1] * b as f64 + cols[i][2] * c as f64)
                            .powi(2)
                    })
                    .sum::<f64>()
                    .sqrt();
                best = best.min(v);
            }
        }
    }
    best
}

/// Bare on-site V of one s Gaussian of width s on the mesh, with analytic M.
fn gaussian_v(cell: &Cell, s: f64, mesh: [usize; 3], scheme: Q0Scheme) -> f64 {
    let omega = cell.volume_bohr3();
    let nq = mesh.iter().product::<usize>() as f64;
    // |M|^2 = exp(-p^2 s^2 / 2) < 1e-17 beyond p s = 9.
    let ecut = 0.5 * (9. / s).powi(2);
    let mesh_cell = MeshCell::new(cell.reciprocal_columns_inverse_bohr(), mesh).unwrap();
    let mut total = 0.;
    for q in mesh_points(mesh) {
        let b = PlaneWaveBasis::at_k(cell, Hartree(ecut), q).unwrap();
        let norms: Vec<f64> = b.momenta().iter().map(|g| g.norm_squared.sqrt()).collect();
        let mut m = ComplexMatrix::zeros(norms.len(), 1).unwrap();
        for (g, p) in norms.iter().enumerate() {
            m[(g, 0)] = C::new((-p * p * s * s / 4.).exp(), 0.);
        }
        let rows: Vec<usize> = (0..norms.len()).collect();
        if norms[0] == 0. {
            let oq = OpticalQ {
                m: &m,
                bare_norms: &norms,
                response_rows: &rows,
                prefactor: 1. / (nq * omega),
                cell: &mesh_cell,
                scheme,
            };
            let v = contract_optical(&oq, None).unwrap().v;
            total += v[(0, 0)].re;
        } else {
            let fq = FiniteQ {
                m: &m,
                bare_norms: &norms,
                response_rows: &rows,
            };
            let (v, _, _) = contract_finite(&fq, None).unwrap();
            total += v[(0, 0)].re / (nq * omega);
        }
    }
    total
}

fn gaussian_cells() -> Vec<(&'static str, Cell)> {
    let h = 4.0;
    vec![
        (
            "cubic",
            Cell::from_user_rows_bohr([[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]]).unwrap(),
        ),
        (
            "fcc",
            Cell::from_user_rows_bohr([[0., h, h], [h, 0., h], [h, h, 0.]]).unwrap(),
        ),
        (
            "skewed",
            Cell::from_user_rows_bohr([[6.0, 0., 0.], [0.7, 5.5, 0.], [0.3, 0.4, 6.5]]).unwrap(),
        ),
    ]
}

fn gaussian_series(meshes: &[usize]) {
    for (label, cell) in gaussian_cells() {
        let d = shortest(&cell);
        let s = d / 12.;
        // Neighbour overlap of two normalized Gaussians: exp(-d^2 / (4 s^2)).
        assert!((-d * d / (4. * s * s)).exp() < 1e-14);
        let exact = (2. / PI).sqrt() / s;
        let mut errors = Vec::new();
        for &n in meshes {
            let mesh = [n; 3];
            let v = gaussian_v(&cell, s, mesh, Q0Scheme::Madelung);
            let mini = gaussian_v(&cell, s, mesh, Q0Scheme::MiniBz);
            let sph = gaussian_v(&cell, s, mesh, Q0Scheme::Sphere);
            println!(
                "{label} {n}^3: exact {:.6} eV; madelung err {:+.4} meV, mini-bz err {:+.3} meV, sphere err {:+.3} meV",
                ev(exact),
                1e3 * ev(v - exact),
                1e3 * ev(mini - exact),
                1e3 * ev(sph - exact)
            );
            errors.push((v - exact).abs());
        }
        let last = errors.len() - 1;
        assert!(
            ev(errors[last]) < 1e-3,
            "{label}: {} meV",
            1e3 * ev(errors[last])
        );
        assert!(
            errors[last] < errors[last - 1] && errors[last - 1] < errors[last - 2],
            "{label}: not decreasing {errors:?}"
        );
    }
}

#[test]
fn gaussian_lattice_bare_v_mesh_series() {
    gaussian_series(&[2, 3, 4, 6, 8]);
}

#[test]
#[ignore = "release: 10^3 mesh"]
fn gaussian_lattice_bare_v_mesh_series_10() {
    gaussian_series(&[6, 8, 10]);
}

/// Analytic Bloch coefficients of a lattice of functions with Fourier
/// transform `hat(p)` at tau: `c_k(G) = Omega^-1/2 hat(k+G) exp(-i (k+G).tau)`.
struct BlochSet {
    miller: Vec<Vec<[i32; 3]>>,
    coefficients: Vec<ComplexMatrix>,
    wrapped: Vec<[f64; 3]>,
    dims: [usize; 3],
}
fn bloch_set(
    cell: &Cell,
    mesh: [usize; 3],
    ecut: f64,
    tau: [f64; 3],
    hats: &[&dyn Fn([f64; 3]) -> C],
) -> BlochSet {
    let omega = cell.volume_bohr3();
    let mut miller = Vec::new();
    let mut coefficients = Vec::new();
    let mut wrapped = Vec::new();
    let mut extent = [0_i32; 3];
    for k in mesh_points(mesh) {
        let b = PlaneWaveBasis::at_k(cell, Hartree(ecut), k).unwrap();
        let mut c = ComplexMatrix::zeros(b.momenta().len(), hats.len()).unwrap();
        for (g, p) in b.momenta().iter().enumerate() {
            let phase = C::from_polar(1., -(0..3).map(|i| p.cartesian[i] * tau[i]).sum::<f64>());
            for (o, hat) in hats.iter().enumerate() {
                c[(g, o)] = hat(p.cartesian) * phase / omega.sqrt();
            }
        }
        let m: Vec<[i32; 3]> = b.vectors().iter().map(|g| g.miller).collect();
        for v in &m {
            for i in 0..3 {
                extent[i] = extent[i].max(v[i].abs());
            }
        }
        miller.push(m);
        coefficients.push(c);
        wrapped.push(b.k_fractional());
    }
    BlochSet {
        miller,
        coefficients,
        wrapped,
        dims: std::array::from_fn(|i| 4 * extent[i] as usize + 6),
    }
}

/// `M^q` on the sphere `|q+G|^2/2 <= ecut_m` from the pair FFT; one k per q
/// when `one_k` (the lattice of non-overlapping functions has k-independent
/// pair densities), every k with weight 1/N_k otherwise.
fn wannier_pairs(
    set: &BlochSet,
    cell: &Cell,
    mesh: [usize; 3],
    q: [f64; 3],
    ecut_m: f64,
    n_orb: usize,
    one_k: bool,
) -> (ComplexMatrix, Vec<f64>) {
    let b = PlaneWaveBasis::at_k(cell, Hartree(ecut_m), q).unwrap();
    let qw = b.k_fractional();
    let miller: Vec<[i32; 3]> = b.vectors().iter().map(|g| g.miller).collect();
    let norms: Vec<f64> = b.momenta().iter().map(|g| g.norm_squared.sqrt()).collect();
    let mut fft = PairFft::new(set.dims, &miller).unwrap();
    let mut pairs = WannierPairs::new(miller.len(), n_orb).unwrap();
    let points = mesh_points(mesh);
    let nk = points.len();
    let window: Vec<usize> = (0..n_orb).collect();
    let mut gauge = ComplexMatrix::zeros(n_orb, n_orb).unwrap();
    for i in 0..n_orb {
        gauge[(i, i)] = C::new(1., 0.);
    }
    let energies = vec![0.; n_orb];
    let ks: Vec<usize> = if one_k { vec![0] } else { (0..nk).collect() };
    let weight = 1. / ks.len() as f64;
    for &k in &ks {
        let km: [usize; 3] =
            std::array::from_fn(|i| (points[k][i] * mesh[i] as f64).round() as usize);
        let qm: [usize; 3] = std::array::from_fn(|i| (q[i] * mesh[i] as f64).round() as usize);
        let kq_idx: [usize; 3] = std::array::from_fn(|i| (km[i] + qm[i]) % mesh[i]);
        let kq = (kq_idx[0] * mesh[1] + kq_idx[1]) * mesh[2] + kq_idx[2];
        let shift: [i32; 3] = std::array::from_fn(|i| {
            (set.wrapped[k][i] + qw[i] - set.wrapped[kq][i]).round() as i32
        });
        let lo = KOrbitals {
            miller: &set.miller[k],
            coefficients: &set.coefficients[k],
            energies: &energies,
        };
        let ro = KOrbitals {
            miller: &set.miller[kq],
            coefficients: &set.coefficients[kq],
            energies: &energies,
        };
        pairs
            .add_k(
                set.dims, &mut fft, lo, &window, &gauge, ro, &window, &gauge, shift, weight,
            )
            .unwrap();
    }
    (pairs.reduce(&dft_mpi::Comm::Single).unwrap(), norms)
}

#[test]
fn wannier_pairs_equal_the_analytic_gaussian_pair_density() {
    let cell = Cell::from_user_rows_bohr([[6.0, 0., 0.], [0.7, 5.5, 0.], [0.3, 0.4, 6.5]]).unwrap();
    let d = shortest(&cell);
    let s = d / 11.;
    assert!((-d * d / (4. * s * s)).exp() < 1e-12);
    let tau = cell.fractional_to_cartesian_bohr([0.13, 0.21, 0.37]);
    let amp = (PI * s * s).powf(-0.75) * (2. * PI * s * s).powf(1.5);
    let hat = move |p: [f64; 3]| {
        C::new(
            amp * (-(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) * s * s / 2.).exp(),
            0.,
        )
    };
    // Orbital tail exp(-p^2 s^2 / 2) below 1e-16 beyond p s = 8.6.
    let ecut = 0.5 * (8.6 / s).powi(2);
    let mesh = [2, 2, 2];
    let set = bloch_set(&cell, mesh, ecut, tau, &[&hat]);
    let ecut_m = 0.5 * (7. / s).powi(2);
    let mut worst = 0_f64;
    for q in mesh_points(mesh) {
        let (m, _) = wannier_pairs(&set, &cell, mesh, q, ecut_m, 1, false);
        let b = PlaneWaveBasis::at_k(&cell, Hartree(ecut_m), q).unwrap();
        for (g, p) in b.momenta().iter().enumerate() {
            let pc = p.cartesian;
            let exact = C::from_polar(
                (-(pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]) * s * s / 4.).exp(),
                -(0..3).map(|i| pc[i] * tau[i]).sum::<f64>(),
            );
            worst = worst.max((m[(g, 0)] - exact).norm());
        }
        if q == [0.; 3] {
            assert!(
                (m[(0, 0)] - C::new(1., 0.)).norm() < 1e-10,
                "M^0(0) = {}",
                m[(0, 0)]
            );
        }
    }
    println!(
        "max |M_FFT - M_analytic| = {worst:.2e} (dims {:?})",
        set.dims
    );
    assert!(worst < 1e-10);
}

/// Returns the last mesh's differences (U, U', J, UU, JJ; Ha) to the script.
fn d_shell_series(meshes: &[usize]) -> [f64; 5] {
    let a = 8.0;
    let cell = Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., a]]).unwrap();
    let s = 0.6;
    // Gaussian factor of the neighbour overlap at d = a, polynomial prefactor < 1e5.
    assert!((-a * a / (4. * s * s)).exp() * 1e5 < 1e-14);
    let norm = (2. / (gamma_7_2() * s.powi(7))).sqrt();
    let radial = move |p: f64| {
        -4. * PI * norm * (2. * PI).sqrt() / 2. * s.powi(7) * p * p * (-p * p * s * s / 2.).exp()
    };
    let hats: Vec<Box<dyn Fn([f64; 3]) -> C>> = (-2..=2_isize)
        .map(|m| {
            Box::new(move |p: [f64; 3]| {
                let pn = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                if pn == 0. {
                    return C::default();
                }
                C::new(
                    radial(pn) * dft_upf::radial::real_spherical_harmonic(2, m, p).unwrap(),
                    0.,
                )
            }) as Box<dyn Fn([f64; 3]) -> C>
        })
        .collect();
    let refs: Vec<&dyn Fn([f64; 3]) -> C> = hats.iter().map(|h| h.as_ref()).collect();
    // Orbital tail p^4 exp(-p^2 s^2) negligible beyond p s = 9.
    let ecut = 0.5 * (9. / s).powi(2);
    let ecut_m = 0.5 * (12. / s).powi(2).min(4. * 2. * ecut);
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/oracles/gto_slater.py");
    let o = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .args(["--l", "2", "--s", &format!("{s}")])
        .output()
        .expect("python3 is required for the R4C oracle scripts");
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let text = String::from_utf8_lossy(&o.stdout);
    let field = |key: &str| -> f64 {
        let at = text.find(&format!("\"{key}\": ")).unwrap() + key.len() + 4;
        text[at..]
            .split([',', '}'])
            .next()
            .unwrap()
            .trim()
            .parse()
            .unwrap()
    };
    let (su, sup, sj, suu, sjj) = (
        field("U"),
        field("U_prime"),
        field("J"),
        field("UU"),
        field("JJ"),
    );
    let mut last = None;
    for &n in meshes {
        let mesh = [n; 3];
        let set = bloch_set(&cell, [1, 1, 1], ecut, [0.; 3], &refs);
        let nq = (n * n * n) as f64;
        let omega = cell.volume_bohr3();
        let mesh_cell = MeshCell::new(cell.reciprocal_columns_inverse_bohr(), mesh).unwrap();
        let mut total = ComplexMatrix::zeros(25, 25).unwrap();
        for q in mesh_points(mesh) {
            // The pair densities of a lattice of non-overlapping functions are
            // k-independent: k = Gamma alone gives M^q (checked for the s
            // lattice in `wannier_pairs_equal_the_analytic_gaussian_pair_density`).
            let (m, norms) = d_shell_pairs(&set, &cell, q, ecut, ecut_m, &refs);
            let rows: Vec<usize> = (0..norms.len()).collect();
            let t = if norms[0] == 0. {
                let m0 = dft_response::crpa::m0_defect(&m, 5);
                println!("d shell M^0(0) defect {m0:.2e}");
                assert!(m0 < 1e-10);
                let oq = OpticalQ {
                    m: &m,
                    bare_norms: &norms,
                    response_rows: &rows,
                    prefactor: 1. / (nq * omega),
                    cell: &mesh_cell,
                    scheme: Q0Scheme::Madelung,
                };
                contract_optical(&oq, None).unwrap().v
            } else {
                let fq = FiniteQ {
                    m: &m,
                    bare_norms: &norms,
                    response_rows: &rows,
                };
                let mut v = contract_finite(&fq, None).unwrap().0;
                for z in v.as_mut_slice() {
                    *z /= nq * omega;
                }
                v
            };
            for (a, b) in total.as_mut_slice().iter_mut().zip(t.as_slice()) {
                *a += b;
            }
        }
        let r = reductions(&total, 5).unwrap();
        let (bu, bup, bj, buu, bjj) = (
            r.u,
            r.u_prime.unwrap(),
            r.j.unwrap(),
            r.hubbard_u,
            r.hubbard_j.unwrap(),
        );
        println!(
            "d shell {n}^3: BAANDI U {:.6} U' {:.6} J {:.6} UU {:.6} JJ {:.6} eV | script U {:.6} U' {:.6} J {:.6} UU {:.6} JJ {:.6} eV | max diff {:.3} meV, |Im| {:.1e}, element U_11,22 {:.6}",
            ev(bu),
            ev(bup),
            ev(bj),
            ev(buu),
            ev(bjj),
            ev(su),
            ev(sup),
            ev(sj),
            ev(suu),
            ev(sjj),
            1e3 * ev([bu - su, bup - sup, bj - sj, buu - suu, bjj - sjj]
                .iter()
                .fold(0_f64, |m, x| m.max(x.abs()))),
            r.max_imaginary,
            ev(element(&total, 5, 0, 0, 1, 1).re)
        );
        last = Some([bu - su, bup - sup, bj - sj, buu - suu, bjj - sjj]);
    }
    last.unwrap()
}

fn gamma_7_2() -> f64 {
    // Gamma(7/2) = 15 sqrt(pi) / 8.
    15. * PI.sqrt() / 8.
}

/// d-shell pair densities at q: left = Gamma functions, right = the
/// functions evaluated at q directly (no umklapp: the q basis is built at q).
fn d_shell_pairs(
    left: &BlochSet,
    cell: &Cell,
    q: [f64; 3],
    ecut: f64,
    ecut_m: f64,
    hats: &[&dyn Fn([f64; 3]) -> C],
) -> (ComplexMatrix, Vec<f64>) {
    let right = bloch_set_at(cell, q, ecut, hats);
    let b = PlaneWaveBasis::at_k(cell, Hartree(ecut_m), q).unwrap();
    let miller: Vec<[i32; 3]> = b.vectors().iter().map(|g| g.miller).collect();
    let norms: Vec<f64> = b.momenta().iter().map(|g| g.norm_squared.sqrt()).collect();
    let mut fft = PairFft::new(left.dims, &miller).unwrap();
    let n = hats.len();
    let mut pairs = WannierPairs::new(miller.len(), n).unwrap();
    let window: Vec<usize> = (0..n).collect();
    let mut gauge = ComplexMatrix::zeros(n, n).unwrap();
    for i in 0..n {
        gauge[(i, i)] = C::new(1., 0.);
    }
    let energies = vec![0.; n];
    // The sphere is centred at the wrapped q (as the engine): k + q_w = k_w + G0.
    let qw = b.k_fractional();
    let shift: [i32; 3] = std::array::from_fn(|i| (qw[i] - right.1[i]).round() as i32);
    pairs
        .add_k(
            left.dims,
            &mut fft,
            KOrbitals {
                miller: &left.miller[0],
                coefficients: &left.coefficients[0],
                energies: &energies,
            },
            &window,
            &gauge,
            KOrbitals {
                miller: &right.0,
                coefficients: &right.2,
                energies: &energies,
            },
            &window,
            &gauge,
            shift,
            1.,
        )
        .unwrap();
    (pairs.into_local(), norms)
}

/// Bloch coefficients at one k (wrapped), returning (miller, wrapped k, coefficients).
fn bloch_set_at(
    cell: &Cell,
    k: [f64; 3],
    ecut: f64,
    hats: &[&dyn Fn([f64; 3]) -> C],
) -> (Vec<[i32; 3]>, [f64; 3], ComplexMatrix) {
    let omega = cell.volume_bohr3();
    let b = PlaneWaveBasis::at_k(cell, Hartree(ecut), k).unwrap();
    let mut c = ComplexMatrix::zeros(b.momenta().len(), hats.len()).unwrap();
    for (g, p) in b.momenta().iter().enumerate() {
        for (o, hat) in hats.iter().enumerate() {
            c[(g, o)] = hat(p.cartesian) / omega.sqrt();
        }
    }
    (
        b.vectors().iter().map(|g| g.miller).collect(),
        b.k_fractional(),
        c,
    )
}

#[test]
fn gaussian_d_shell_against_the_slater_script_small_mesh() {
    // Debug run at 2^3: J (no head, M_ij(0) = 0 for i != j) converges fast
    // and is gated here; U, U', UU, JJ carry the O(1/N_q) remainder of the
    // q = 0 cell and are gated by the release series.
    let d = d_shell_series(&[2]);
    assert!(ev(d[2].abs()) < 1e-3, "J at 2^3: {} meV", 1e3 * ev(d[2]));
}

#[test]
#[ignore = "release: d shell mesh series up to 8^3"]
fn gaussian_d_shell_against_the_slater_script() {
    let d = d_shell_series(&[4, 6, 8]);
    let worst = d.iter().fold(0_f64, |m, x| m.max(x.abs()));
    assert!(ev(worst) < 1e-3, "d shell at 8^3: {} meV", 1e3 * ev(worst));
}

#[test]
fn single_pole_screened_model_matches_the_script() {
    let (a, s, delta, n, ecut) = (7.0_f64, 0.7_f64, -0.6_f64, 3_usize, 12.0_f64);
    let cell = Cell::from_user_rows_bohr([[a, 0., 0.], [0., a, 0.], [0., 0., a]]).unwrap();
    let omega = cell.volume_bohr3();
    let script = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/oracles/single_pole_screening.py");
    for qi in [[1_usize, 0, 2], [0, 1, 0], [1, 1, 1]] {
        let q: [f64; 3] = std::array::from_fn(|i| qi[i] as f64 / n as f64);
        let b = PlaneWaveBasis::at_k(&cell, Hartree(ecut), q).unwrap();
        let ps: Vec<[f64; 3]> = b.momenta().iter().map(|g| g.cartesian).collect();
        let norms: Vec<f64> = b.momenta().iter().map(|g| g.norm_squared.sqrt()).collect();
        let ng = ps.len();
        let mut m = ComplexMatrix::zeros(ng, 1).unwrap();
        let mut rho = ComplexMatrix::zeros(ng, 1).unwrap();
        for g in 0..ng {
            let e = (-norms[g] * norms[g] * s * s / 4.).exp();
            m[(g, 0)] = C::new(e, 0.);
            rho[(g, 0)] = C::new(0., -(s / 2_f64.sqrt()) * ps[g][0] * e);
        }
        // N_k identical transitions with s_k = 2 / (N_k Omega): one column of weight 2 / Omega.
        let mut acc = Accumulator::new(ng, &[0.], false, 1).unwrap();
        acc.add_weighted(&rho, &[delta], &[2. / omega], None)
            .unwrap();
        let chi0 = acc.reduce(&dft_mpi::Comm::Single).unwrap();
        let rows: Vec<usize> = (0..ng).collect();
        let (v, u, stats) = contract_finite(
            &FiniteQ {
                m: &m,
                bare_norms: &norms,
                response_rows: &rows,
            },
            Some(&chi0),
        )
        .unwrap();
        let o = Command::new("python3")
            .arg("-I")
            .arg(&script)
            .args([
                "--a",
                &format!("{a}"),
                "--s",
                &format!("{s}"),
                "--delta",
                &format!("{delta}"),
            ])
            .args([
                "--mesh",
                &n.to_string(),
                "--ecut",
                &format!("{ecut}"),
                "--q",
            ])
            .args(qi.iter().map(|x| x.to_string()))
            .output()
            .expect("python3 is required for the R4C oracle scripts");
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        let text = String::from_utf8_lossy(&o.stdout);
        let field = |key: &str| -> f64 {
            let at = text.find(&format!("\"{key}\": ")).unwrap() + key.len() + 4;
            text[at..]
                .split([',', '}'])
                .next()
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        };
        let (pv, pu, png) = (field("V"), field("U"), field("n_g"));
        let du = (u[0][(0, 0)].re - pu).abs() / pu.abs();
        let dv = (v[(0, 0)].re - pv).abs() / pv.abs();
        println!(
            "single pole q {qi:?}: N_G {ng} (script {png}), V rel diff {dv:.2e}, U rel diff {du:.2e}, U/V {:.6}, pivot {:.4}",
            pu / pv,
            stats.min_pivot
        );
        assert_eq!(ng as f64, png);
        assert!(dv < 1e-12 && du < 1e-10, "q {qi:?}: dV {dv:e} dU {du:e}");
        assert!(u[0][(0, 0)].im.abs() < 1e-12 * pu.abs());
    }
}
