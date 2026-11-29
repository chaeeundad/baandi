//! R4A-PROJECTORS slice 1 internal oracles (`docs/roadmap/crpa-r4-design.md`
//! sections 3 and 7; ticket scope items 1, 2, 6 and 7) on a synthetic
//! plane-wave crystal: Gaussian wells in cubic and skewed cells, exact dense
//! diagonalization of `H_k = |k+G|^2/2 + V(G-G')` on a full Gamma-centred
//! mesh, Gaussian s and p trial orbitals. Not reference evidence.
//!
//! Gates (pre-registered in the ticket):
//! - Loewdin covariance: random Bloch phases and random unitary rotations
//!   inside degenerate band sets leave `w_i(r)`, `H(R)`, the spreads and
//!   `p_mk` unchanged (1e-10). Under a rotation inside a degenerate set only
//!   the per-set sum of `p_mk` (the projector trace on that eigenspace) is a
//!   gauge-invariant number; the individual `p_mk` of the set are not, so the
//!   test checks the per-set sums there and the individual weights under
//!   pure phase changes.
//! - `Omega_I` and `p_mk` invariant under `U(k) -> U(k) Q(k)` with random
//!   unitary `Q(k)` (1e-12); `Omega_tilde` changes (asserted).
//! - BvK supercell norm 1 and `M^0_ij(G = 0) = delta_ij` (1e-10); grid
//!   centers against spread-functional centers (reported).
//! - Wannier interpolation reproduces the window eigenvalues on the mesh
//!   (isolated window, 1e-12 Ha); the off-mesh error decreases with the mesh
//!   on an analytic band (asserted) and is recorded for the plane-wave band,
//!   whose sphere basis adds a basis-change floor (`--nocapture`).
//! - `CorrelatedSubspace` constructor accepts the Loewdin and imported
//!   gauges and rejects broken contracts.
//!
//! Fast gate: `cargo test -p dft-response --test subspace_gauge -- --nocapture`
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use dft_response::subspace::{
    ChannelGauge, CorrelatedSubspace, CorrelatedSubspaceParts, DEFAULT_SINGULAR_TOLERANCE,
    GaugeKind, KProjection, OrbitalLabel, ReferenceKind, build_real_space_hamiltonian, embed_gauge,
    project_k, subspace_weights,
};
use dft_response::wannier::{
    BVectorSet, KNeighbor, SpreadReport, bloch_overlap, evaluate_spreads, find_bvector_shells,
    mesh_neighbors,
};
use dft_response::wfgrid::{BlochSet, GridBox, wannier_on_box};
use num_complex::Complex64;
use std::f64::consts::{PI, TAU};

fn det_rng(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let x = ((*seed >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * x - 1.0
}

fn random_unitary(n: usize, seed: &mut u64) -> ComplexMatrix {
    let mut h = ComplexMatrix::zeros(n, n).unwrap();
    for j in 0..n {
        h[(j, j)] = Complex64::new(det_rng(seed), 0.0);
        for i in (j + 1)..n {
            let z = Complex64::new(det_rng(seed), det_rng(seed));
            h[(i, j)] = z;
            h[(j, i)] = z.conj();
        }
    }
    hermitian_eigh(&h).unwrap().1
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Exactly diagonalized plane-wave crystal on a full Gamma-centred mesh.
struct Crystal {
    lattice: [[f64; 3]; 3],
    recip: [[f64; 3]; 3],
    volume: f64,
    mesh: [usize; 3],
    sites: Vec<[f64; 3]>,
    k_mesh: Vec<[f64; 3]>,
    k_basis: Vec<[f64; 3]>,
    miller: Vec<Vec<[i32; 3]>>,
    coeffs: Vec<ComplexMatrix>,
    eigs: Vec<Vec<f64>>,
    ecut: f64,
    bands: usize,
}

const DEPTH: f64 = 4.0;
const WIDTH: f64 = 1.5;

fn cart(recip: &[[f64; 3]; 3], f: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|c| f[0] * recip[0][c] + f[1] * recip[1][c] + f[2] * recip[2][c])
}

fn solve_k(
    lattice: &[[f64; 3]; 3],
    recip: &[[f64; 3]; 3],
    volume: f64,
    sites: &[[f64; 3]],
    ecut: f64,
    kb: [f64; 3],
    bands: usize,
) -> (Vec<[i32; 3]>, ComplexMatrix, Vec<f64>) {
    let _ = lattice;
    // Sphere |k+G|^2/2 <= ecut (production convention).
    let centre = kb;
    let mut miller = Vec::new();
    let bound = 8;
    for a in -bound..=bound {
        for b in -bound..=bound {
            for c in -bound..=bound {
                let q = cart(
                    recip,
                    [
                        centre[0] + a as f64,
                        centre[1] + b as f64,
                        centre[2] + c as f64,
                    ],
                );
                if 0.5 * dot(q, q) <= ecut {
                    miller.push([a, b, c]);
                }
            }
        }
    }
    let n = miller.len();
    let mut h = ComplexMatrix::zeros(n, n).unwrap();
    let pref = DEPTH * PI.powf(1.5) * WIDTH.powi(3) / volume;
    for j in 0..n {
        for i in 0..n {
            let dm = [
                (miller[i][0] - miller[j][0]) as f64,
                (miller[i][1] - miller[j][1]) as f64,
                (miller[i][2] - miller[j][2]) as f64,
            ];
            let dg = cart(recip, dm);
            let mut s = Complex64::default();
            for tau in sites {
                s += Complex64::from_polar(1.0, -dot(dg, *tau));
            }
            let mut v = -pref * (-dot(dg, dg) * WIDTH * WIDTH / 4.0).exp() * s;
            if i == j {
                let q = cart(recip, std::array::from_fn(|a| kb[a] + miller[i][a] as f64));
                v += 0.5 * dot(q, q);
            }
            h[(i, j)] = v;
        }
    }
    let (e, v) = hermitian_eigh(&h).unwrap();
    let mut c = ComplexMatrix::zeros(n, bands).unwrap();
    for b in 0..bands {
        c.column_mut(b).copy_from_slice(v.column(b));
    }
    (miller, c, e[..bands].to_vec())
}

impl Crystal {
    fn new(
        rows: [[f64; 3]; 3],
        sites_frac: &[[f64; 3]],
        mesh: [usize; 3],
        ecut: f64,
        bands: usize,
    ) -> Self {
        let volume = dot(rows[0], cross(rows[1], rows[2]));
        let recip = [
            cross(rows[1], rows[2]).map(|x| TAU * x / volume),
            cross(rows[2], rows[0]).map(|x| TAU * x / volume),
            cross(rows[0], rows[1]).map(|x| TAU * x / volume),
        ];
        let sites: Vec<[f64; 3]> = sites_frac
            .iter()
            .map(|f| {
                std::array::from_fn(|c| f[0] * rows[0][c] + f[1] * rows[1][c] + f[2] * rows[2][c])
            })
            .collect();
        let mut out = Self {
            lattice: rows,
            recip,
            volume: volume.abs(),
            mesh,
            sites,
            k_mesh: vec![],
            k_basis: vec![],
            miller: vec![],
            coeffs: vec![],
            eigs: vec![],
            ecut,
            bands,
        };
        for i0 in 0..mesh[0] {
            for i1 in 0..mesh[1] {
                for i2 in 0..mesh[2] {
                    let km = [
                        i0 as f64 / mesh[0] as f64,
                        i1 as f64 / mesh[1] as f64,
                        i2 as f64 / mesh[2] as f64,
                    ];
                    let kb = km.map(|x| if x >= 0.5 { x - 1.0 } else { x });
                    let (m, c, e) = out.solve(kb);
                    out.k_mesh.push(km);
                    out.k_basis.push(kb);
                    out.miller.push(m);
                    out.coeffs.push(c);
                    out.eigs.push(e);
                }
            }
        }
        out
    }
    fn solve(&self, kb: [f64; 3]) -> (Vec<[i32; 3]>, ComplexMatrix, Vec<f64>) {
        solve_k(
            &self.lattice,
            &self.recip,
            self.volume,
            &self.sites,
            self.ecut,
            kb,
            self.bands,
        )
    }
    fn nk(&self) -> usize {
        self.k_mesh.len()
    }
    /// Gaussian s (and p) trial orbitals on every site at k index `k`.
    fn trial(&self, k: usize, with_p: bool) -> ComplexMatrix {
        let per_site = if with_p { 4 } else { 1 };
        let n_orb = per_site * self.sites.len();
        let m = &self.miller[k];
        let mut g = ComplexMatrix::zeros(m.len(), n_orb).unwrap();
        for (row, mi) in m.iter().enumerate() {
            let q = cart(
                &self.recip,
                std::array::from_fn(|a| self.k_basis[k][a] + mi[a] as f64),
            );
            let env = (-0.5 * dot(q, q)).exp();
            for (s, tau) in self.sites.iter().enumerate() {
                let phase = Complex64::from_polar(env, -dot(q, *tau));
                g[(row, per_site * s)] = phase;
                if with_p {
                    for c in 0..3 {
                        g[(row, per_site * s + 1 + c)] = Complex64::new(0.0, -q[c]) * phase;
                    }
                }
            }
        }
        g
    }
    fn neighbors(&self) -> (BVectorSet, Vec<Vec<KNeighbor>>) {
        let bset = find_bvector_shells(self.recip, self.mesh).unwrap();
        let nb = mesh_neighbors(self.mesh, &bset);
        (bset, nb)
    }
    fn overlaps(
        &self,
        coeffs: &[ComplexMatrix],
        neighbors: &[Vec<KNeighbor>],
    ) -> Vec<Vec<ComplexMatrix>> {
        neighbors
            .iter()
            .enumerate()
            .map(|(k, list)| {
                list.iter()
                    .map(|nb| {
                        let kn = nb.neighbor_k_index;
                        let dg: [i32; 3] = std::array::from_fn(|a| {
                            let b = self.k_mesh[kn][a] + nb.g_shift[a] as f64 - self.k_mesh[k][a];
                            (self.k_basis[k][a] + b - self.k_basis[kn][a]).round() as i32
                        });
                        bloch_overlap(
                            &self.miller[k],
                            &coeffs[k],
                            &self.miller[kn],
                            &coeffs[kn],
                            dg,
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .collect()
    }
    fn grid_dims(&self) -> [usize; 3] {
        std::array::from_fn(|a| {
            let (lo, hi) = self
                .miller
                .iter()
                .flatten()
                .fold((i32::MAX, i32::MIN), |(l, h), m| (l.min(m[a]), h.max(m[a])));
            (hi - lo + 1) as usize
        })
    }
}

/// Loewdin projection, H(R), spreads and grid functions of one coefficient set.
struct Projected {
    projections: Vec<KProjection>,
    spreads: SpreadReport,
    hr: dft_response::subspace::RealSpaceHamiltonian,
    grid: Vec<Vec<Complex64>>,
}

fn project_all(
    cr: &Crystal,
    coeffs: &[ComplexMatrix],
    window: &[usize],
    with_p: bool,
) -> Projected {
    let projections: Vec<KProjection> = (0..cr.nk())
        .map(|k| {
            project_k(
                &coeffs[k],
                &cr.eigs[k],
                &cr.trial(k, with_p),
                window,
                DEFAULT_SINGULAR_TOLERANCE,
            )
            .unwrap()
        })
        .collect();
    let (bset, nb) = cr.neighbors();
    let ov = cr.overlaps(coeffs, &nb);
    let full: Vec<ComplexMatrix> = projections
        .iter()
        .map(|p| embed_gauge(&p.window_bands, &p.gauge, cr.bands).unwrap())
        .collect();
    let spreads = evaluate_spreads(&bset, &nb, &ov, &full).unwrap();
    let hk: Vec<ComplexMatrix> = projections
        .iter()
        .map(|p| p.hamiltonian_k.clone())
        .collect();
    let hr = build_real_space_hamiltonian(cr.lattice, cr.mesh, &cr.k_mesh, &hk).unwrap();
    let windows: Vec<Vec<usize>> = projections.iter().map(|p| p.window_bands.clone()).collect();
    let gauges: Vec<ComplexMatrix> = projections.iter().map(|p| p.gauge.clone()).collect();
    let grid = wannier_on_box(
        cr.mesh,
        cr.volume,
        BlochSet {
            k_basis_fractional: &cr.k_basis,
            miller: &cr.miller,
            coefficients: coeffs,
        },
        &windows,
        &gauges,
        GridBox::home_with_margin(cr.mesh, cr.grid_dims(), 1),
    )
    .unwrap()
    .values;
    Projected {
        projections,
        spreads,
        hr,
        grid,
    }
}

fn max_abs_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

fn compare_spreads(a: &SpreadReport, b: &SpreadReport) -> f64 {
    let mut d = (a.omega_i_bohr2 - b.omega_i_bohr2)
        .abs()
        .max((a.omega_tilde_bohr2 - b.omega_tilde_bohr2).abs())
        .max((a.omega_total_bohr2 - b.omega_total_bohr2).abs());
    for (x, y) in a.orbital_spreads_bohr2.iter().zip(&b.orbital_spreads_bohr2) {
        d = d.max((x - y).abs());
    }
    for (x, y) in a.centers_bohr.iter().zip(&b.centers_bohr) {
        for c in 0..3 {
            d = d.max((x[c] - y[c]).abs());
        }
    }
    d
}

#[test]
fn loewdin_covariance_under_bloch_phases_and_degenerate_rotations() {
    let cr = Crystal::new(
        [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
        &[[0.0, 0.0, 0.0]],
        [2, 2, 2],
        3.5,
        8,
    );
    let window: Vec<usize> = (0..cr.bands).collect();
    let base = project_all(&cr, &cr.coeffs, &window, true);
    let mut seed = 7u64;
    // (a) random Bloch phases only; (b) phases plus random unitary rotations
    // inside every degenerate set (|e_m - e_n| < 1e-9 Ha) of the window.
    for rotate in [false, true] {
        let mut groups_rotated = 0usize;
        let mut group_lists = Vec::with_capacity(cr.nk());
        let coeffs: Vec<ComplexMatrix> = (0..cr.nk())
            .map(|k| {
                let c = &cr.coeffs[k];
                let mut q = ComplexMatrix::zeros(cr.bands, cr.bands).unwrap();
                for m in 0..cr.bands {
                    q[(m, m)] = Complex64::from_polar(1.0, PI * det_rng(&mut seed));
                }
                let mut groups: Vec<Vec<usize>> = Vec::new();
                for m in 0..cr.bands {
                    match groups.last_mut() {
                        Some(g)
                            if (cr.eigs[k][m] - cr.eigs[k][*g.last().unwrap()]).abs() < 1e-9 =>
                        {
                            g.push(m)
                        }
                        _ => groups.push(vec![m]),
                    }
                }
                if rotate {
                    for g in groups.iter().filter(|g| g.len() > 1) {
                        groups_rotated += 1;
                        let r = random_unitary(g.len(), &mut seed);
                        let mut block = ComplexMatrix::zeros(cr.bands, cr.bands).unwrap();
                        for m in 0..cr.bands {
                            block[(m, m)] = Complex64::new(1.0, 0.0);
                        }
                        for (a, &ga) in g.iter().enumerate() {
                            for (b, &gb) in g.iter().enumerate() {
                                block[(ga, gb)] = r[(a, b)];
                            }
                        }
                        q = gemm(&q, MatrixOp::Identity, &block, MatrixOp::Identity).unwrap();
                    }
                }
                group_lists.push(groups);
                gemm(c, MatrixOp::Identity, &q, MatrixOp::Identity).unwrap()
            })
            .collect();
        if rotate {
            assert!(
                groups_rotated > 0,
                "the cubic fixture must contain degenerate sets"
            );
        }
        let moved = project_all(&cr, &coeffs, &window, true);
        let mut hr_d = 0.0_f64;
        for (a, b) in base.hr.hoppings.iter().zip(&moved.hr.hoppings) {
            hr_d = hr_d.max(max_abs_diff(a.as_slice(), b.as_slice()));
        }
        let mut w_d = 0.0_f64;
        let mut w_max = 0.0_f64;
        for (a, b) in base.grid.iter().zip(&moved.grid) {
            w_d = w_d.max(max_abs_diff(a, b));
            w_max = a.iter().map(|z| z.norm()).fold(w_max, f64::max);
        }
        let sp_d = compare_spreads(&base.spreads, &moved.spreads);
        let mut p_d = 0.0_f64;
        for (k, (a, b)) in base.projections.iter().zip(&moved.projections).enumerate() {
            for g in &group_lists[k] {
                let sa: f64 = g.iter().map(|&m| a.band_weights[m]).sum();
                let sb: f64 = g.iter().map(|&m| b.band_weights[m]).sum();
                p_d = p_d.max((sa - sb).abs());
                if !rotate {
                    for &m in g {
                        p_d = p_d.max((a.band_weights[m] - b.band_weights[m]).abs());
                    }
                }
            }
        }
        println!(
            "Loewdin covariance (rotate degenerate sets: {rotate}, sets rotated {groups_rotated}): max|dH(R)| = {hr_d:.3e} Ha, max|dw| = {w_d:.3e} (max |w| {w_max:.3e} Bohr^-3/2), spreads {sp_d:.3e} Bohr^2, p_mk {p_d:.3e}"
        );
        assert!(hr_d <= 1e-10, "H(R) changed by {hr_d:.3e}");
        assert!(w_d <= 1e-10, "w(r) changed by {w_d:.3e}");
        assert!(sp_d <= 1e-10, "spreads changed by {sp_d:.3e}");
        assert!(p_d <= 1e-10, "p_mk changed by {p_d:.3e}");
    }
}

#[test]
fn projector_quantities_invariant_under_subspace_rotation() {
    let cr = Crystal::new(
        [[6.0, 0.0, 0.0], [0.8, 5.6, 0.0], [0.3, 0.5, 6.3]],
        &[[0.1, 0.2, 0.3]],
        [2, 2, 2],
        3.5,
        7,
    );
    let window: Vec<usize> = (0..cr.bands).collect();
    let base = project_all(&cr, &cr.coeffs, &window, true);
    let (bset, nb) = cr.neighbors();
    let ov = cr.overlaps(&cr.coeffs, &nb);
    let mut seed = 99u64;
    let rotated: Vec<ComplexMatrix> = base
        .projections
        .iter()
        .map(|p| {
            let q = random_unitary(p.gauge.cols(), &mut seed);
            gemm(&p.gauge, MatrixOp::Identity, &q, MatrixOp::Identity).unwrap()
        })
        .collect();
    let full: Vec<ComplexMatrix> = rotated
        .iter()
        .zip(&base.projections)
        .map(|(u, p)| embed_gauge(&p.window_bands, u, cr.bands).unwrap())
        .collect();
    let spreads = evaluate_spreads(&bset, &nb, &ov, &full).unwrap();
    let d_omega_i = (spreads.omega_i_bohr2 - base.spreads.omega_i_bohr2).abs();
    let d_tilde = (spreads.omega_tilde_bohr2 - base.spreads.omega_tilde_bohr2).abs();
    let mut d_p = 0.0_f64;
    for (u, p) in rotated.iter().zip(&base.projections) {
        let w = subspace_weights(&p.window_bands, u, cr.bands).unwrap();
        for (a, b) in w.iter().zip(&p.band_weights) {
            d_p = d_p.max((a - b).abs());
        }
    }
    println!(
        "U -> U Q: |dOmega_I| = {d_omega_i:.3e} Bohr^2, max|dp_mk| = {d_p:.3e}, |dOmega_tilde| = {d_tilde:.3e} Bohr^2 (Omega_I {:.6}, Omega_tilde {:.6} -> {:.6})",
        base.spreads.omega_i_bohr2, base.spreads.omega_tilde_bohr2, spreads.omega_tilde_bohr2
    );
    assert!(d_omega_i <= 1e-12, "Omega_I changed by {d_omega_i:.3e}");
    assert!(d_p <= 1e-12, "p_mk changed by {d_p:.3e}");
    assert!(
        d_tilde > 1e-6,
        "Omega_tilde must be gauge dependent, changed only {d_tilde:.3e}"
    );
}

fn handoff_parts(
    cr: &Crystal,
    projections: &[KProjection],
    kind: GaugeKind,
) -> CorrelatedSubspaceParts {
    let n_orb = projections[0].gauge.cols();
    CorrelatedSubspaceParts {
        mesh: cr.mesh,
        k_mesh_fractional: cr.k_mesh.clone(),
        k_basis_fractional: cr.k_basis.clone(),
        bands: cr.bands,
        gauge_kind: kind,
        reference_kind: ReferenceKind::ValenceMaximum,
        reference_energy_ha: cr.eigs.iter().map(|e| e[0]).fold(f64::MIN, f64::max),
        orbitals: (0..n_orb)
            .map(|i| OrbitalLabel {
                label: format!("trial {i}"),
                atom: Some(0),
                l: None,
                m: None,
                site_bohr: Some(cr.sites[0]),
            })
            .collect(),
        channels: vec![ChannelGauge {
            windows: projections.iter().map(|p| p.window_bands.clone()).collect(),
            gauges: projections.iter().map(|p| p.gauge.clone()).collect(),
            weights: projections.iter().map(|p| p.band_weights.clone()).collect(),
            occupations: (0..cr.nk())
                .map(|_| {
                    (0..cr.bands)
                        .map(|b| if b == 0 { 1.0 } else { 0.0 })
                        .collect()
                })
                .collect(),
            centers_bohr: vec![cr.sites[0]; n_orb],
        }],
        fingerprint: "test".into(),
    }
}

#[test]
fn wannier_grid_norm_overlap_centers_and_handoff_contract() {
    let cr = Crystal::new(
        [[6.0, 0.0, 0.0], [0.8, 5.6, 0.0], [0.3, 0.5, 6.3]],
        &[[0.1, 0.2, 0.3]],
        [3, 2, 2],
        3.0,
        6,
    );
    let window: Vec<usize> = (0..cr.bands).collect();
    let base = project_all(&cr, &cr.coeffs, &window, true);
    let windows: Vec<Vec<usize>> = base
        .projections
        .iter()
        .map(|p| p.window_bands.clone())
        .collect();
    let gauges: Vec<ComplexMatrix> = base.projections.iter().map(|p| p.gauge.clone()).collect();
    let bloch = BlochSet {
        k_basis_fractional: &cr.k_basis,
        miller: &cr.miller,
        coefficients: &cr.coeffs,
    };
    let full = wannier_on_box(
        cr.mesh,
        cr.volume,
        bloch,
        &windows,
        &gauges,
        GridBox::supercell(cr.mesh, cr.grid_dims()),
    )
    .unwrap();
    let norms = full.norms();
    let overlap = full.overlap().unwrap();
    let mut m0 = 0.0_f64;
    for i in 0..overlap.rows() {
        for j in 0..overlap.cols() {
            let t = if i == j { 1.0 } else { 0.0 };
            m0 = m0.max((overlap[(i, j)] - Complex64::new(t, 0.0)).norm());
        }
    }
    let norm_d = norms.iter().map(|n| (n - 1.0).abs()).fold(0.0, f64::max);
    println!(
        "BvK supercell ({:?} cells, grid {:?}, s+p on 6 bands): max|norm - 1| = {norm_d:.3e}, max|M0 - I| = {m0:.3e}",
        cr.mesh,
        cr.grid_dims()
    );
    assert!(norm_d <= 1e-10, "supercell norm defect {norm_d:.3e}");
    assert!(m0 <= 1e-10, "M^0(G=0) defect {m0:.3e}");

    // Centers: the isolated s band on a 3x3x3 mesh (a box symmetric about
    // the home cell). Grid centroid against the finite-difference spread
    // center: the difference is the b-vector discretization error plus the
    // box truncation; reported, not gated.
    let s_cr = Crystal::new(
        [[6.0, 0.0, 0.0], [0.8, 5.6, 0.0], [0.3, 0.5, 6.3]],
        &[[0.1, 0.2, 0.3]],
        [3, 3, 3],
        3.0,
        2,
    );
    let s = project_all(&s_cr, &s_cr.coeffs, &[0], false);
    let s_windows: Vec<Vec<usize>> = vec![vec![0]; s_cr.nk()];
    let s_gauges: Vec<ComplexMatrix> = s.projections.iter().map(|p| p.gauge.clone()).collect();
    let home = wannier_on_box(
        s_cr.mesh,
        s_cr.volume,
        BlochSet {
            k_basis_fractional: &s_cr.k_basis,
            miller: &s_cr.miller,
            coefficients: &s_cr.coeffs,
        },
        &s_windows,
        &s_gauges,
        GridBox::home_with_margin(s_cr.mesh, s_cr.grid_dims(), 1),
    )
    .unwrap();
    let centers = home.centers_bohr(s_cr.lattice);
    let mut c_d = 0.0_f64;
    for (a, b) in centers.iter().zip(&s.spreads.centers_bohr) {
        let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        c_d = c_d.max(dot(d, d).sqrt());
    }
    println!(
        "isolated s band, mesh 3^3: grid centroid {:?} Bohr, spread center {:?} Bohr, site {:?} Bohr, distance {c_d:.4e} Bohr (reported)",
        centers[0], s.spreads.centers_bohr[0], s_cr.sites[0]
    );
    // Sanity bound only (not a pre-registered gate): a sign or origin error
    // would put the centers about a cell length apart.
    assert!(c_d < 0.5, "grid and spread centers {c_d} Bohr apart");

    // Handoff contract: Loewdin accepted, broken parts rejected.
    let ok =
        CorrelatedSubspace::new(handoff_parts(&cr, &base.projections, GaugeKind::Loewdin)).unwrap();
    assert!(ok.max_orthonormality_defect() <= 1e-12);
    assert!(ok.max_weight_sum_defect() <= 1e-12);
    assert_eq!(ok.spin_factor(), 2.0);
    let pop: f64 = ok.populations(0).unwrap().iter().sum();
    let window_electrons: f64 = 2.0
        * (0..cr.nk())
            .map(|k| base.projections[k].band_weights[0])
            .sum::<f64>()
        / cr.nk() as f64;
    assert!((pop - window_electrons).abs() < 1e-12);
    for k in 0..cr.nk() {
        let g = ok.full_gauge(0, k).unwrap();
        assert_eq!(g.rows(), cr.bands);
    }
    let mut bad = handoff_parts(&cr, &base.projections, GaugeKind::Loewdin);
    bad.k_mesh_fractional.swap(0, 1);
    assert!(CorrelatedSubspace::new(bad).is_err(), "mesh order");
    let mut bad = handoff_parts(&cr, &base.projections, GaugeKind::Loewdin);
    bad.k_basis_fractional[1] = cr.k_mesh[1].map(|x| x + 1.0);
    assert!(CorrelatedSubspace::new(bad).is_err(), "basis not wrapped");
    let mut bad = handoff_parts(&cr, &base.projections, GaugeKind::Loewdin);
    bad.channels[0].weights[0][0] += 1e-9;
    assert!(CorrelatedSubspace::new(bad).is_err(), "weights tampered");
    let mut bad = handoff_parts(&cr, &base.projections, GaugeKind::Loewdin);
    bad.channels[0].occupations[0][0] = 1.5;
    assert!(CorrelatedSubspace::new(bad).is_err(), "occupation range");
    // A 1e-9 perturbation of U breaks the Loewdin gate but passes the
    // imported-gauge gate (1e-8), with weights recomputed from the gauge.
    let mut skew = handoff_parts(&cr, &base.projections, GaugeKind::Loewdin);
    skew.channels[0].gauges[0][(0, 0)] *= 1.0 + 1e-9;
    skew.channels[0].weights[0] = subspace_weights(
        &skew.channels[0].windows[0],
        &skew.channels[0].gauges[0],
        cr.bands,
    )
    .unwrap();
    assert!(
        CorrelatedSubspace::new(skew.clone()).is_err(),
        "Loewdin gate"
    );
    skew.gauge_kind = GaugeKind::Imported;
    assert!(CorrelatedSubspace::new(skew).is_ok(), "imported gate");
}

#[test]
fn interpolation_exact_on_mesh_and_converges_with_mesh() {
    let rows = [[6.0, 0.0, 0.0], [0.8, 5.6, 0.0], [0.3, 0.5, 6.3]];
    let off_mesh: [[f64; 3]; 3] = [[0.13, 0.27, 0.41], [0.37, -0.11, 0.29], [0.45, 0.05, -0.33]];
    let mut errors = Vec::new();
    for n in [2usize, 3, 4] {
        let cr = Crystal::new(rows, &[[0.1, 0.2, 0.3]], [n, n, n], 3.0, 4);
        // Two sites with s orbitals: the two lowest (bonding, antibonding)
        // bands form a window of exactly N_orb = 2 bands.
        let pair = Crystal::new(
            rows,
            &[[0.1, 0.2, 0.3], [0.55, 0.6, 0.75]],
            [n, n, n],
            3.0,
            4,
        );
        // Isolated one-band window (the lowest, s-like band) and the window
        // of exactly N_orb = 2 bands of the two-site cell.
        for (window, two_sites) in [(vec![0usize], false), (vec![0usize, 1], true)] {
            let (cr, with_p) = (if two_sites { &pair } else { &cr }, false);
            let p = project_all(cr, &cr.coeffs, &window, with_p);
            let mut on_mesh = 0.0_f64;
            for (k, km) in cr.k_mesh.iter().enumerate() {
                let e = p.hr.interpolate_eigenvalues(*km).unwrap();
                for (b, &x) in e.iter().enumerate() {
                    on_mesh = on_mesh.max((x - cr.eigs[k][window[b]]).abs());
                }
            }
            assert!(
                on_mesh <= 1e-12,
                "mesh {n}: on-mesh interpolation error {on_mesh:.3e} Ha (window {window:?})"
            );
            if !two_sites {
                let mut off = 0.0_f64;
                for k in off_mesh {
                    let kb = k.map(|x| x - x.round());
                    let exact = cr.solve(kb).2[0];
                    let e = p.hr.interpolate_eigenvalues(k).unwrap()[0];
                    off = off.max((e - exact).abs());
                }
                println!(
                    "mesh {n}^3: isolated s band: on-mesh error {on_mesh:.3e} Ha, off-mesh max error {off:.3e} Ha"
                );
                errors.push(off);
            } else {
                println!(
                    "mesh {n}^3: two-site s window of 2 bands: on-mesh error {on_mesh:.3e} Ha"
                );
            }
        }
    }
    println!(
        "plane-wave s band off-mesh errors {errors:?} Ha (recorded; the sphere basis |k+G|^2/2 <= E_cut changes with k, which puts a basis-change floor under the interpolation error)"
    );

    // Convergence with the mesh on an analytic band (no basis noise):
    // E(k) = sum_R t(R) cos(2 pi k.R), t(R) = -0.1 exp(-|R| / 2 Bohr) for
    // |R_i| <= 6, carried by random orthonormal Bloch vectors through
    // project_k and the Wigner-Seitz Fourier transform.
    let lattice = rows;
    let band = |k: [f64; 3]| -> f64 {
        let mut e = 0.0;
        for a in -6i32..=6 {
            for b in -6i32..=6 {
                for c in -6i32..=6 {
                    let r: [f64; 3] = std::array::from_fn(|x| {
                        a as f64 * lattice[0][x]
                            + b as f64 * lattice[1][x]
                            + c as f64 * lattice[2][x]
                    });
                    let t = -0.1 * (-dot(r, r).sqrt() / 2.0).exp();
                    e += t * (TAU * (k[0] * a as f64 + k[1] * b as f64 + k[2] * c as f64)).cos();
                }
            }
        }
        e
    };
    let mut seed = 5u64;
    let mut analytic = Vec::new();
    for n in [2usize, 4, 6] {
        let mesh = [n, n, n];
        let mut ks = Vec::new();
        let mut hk = Vec::new();
        for i0 in 0..n {
            for i1 in 0..n {
                for i2 in 0..n {
                    let k = [
                        i0 as f64 / n as f64,
                        i1 as f64 / n as f64,
                        i2 as f64 / n as f64,
                    ];
                    let e0 = band(k);
                    let mut bloch = random_unitary(6, &mut seed);
                    bloch.resize_columns(3).unwrap();
                    let mut trial = ComplexMatrix::zeros(6, 1).unwrap();
                    let phase = Complex64::from_polar(0.9, PI * det_rng(&mut seed));
                    for g in 0..6 {
                        trial[(g, 0)] = bloch[(g, 0)] * phase + bloch[(g, 2)] * 0.2;
                    }
                    let p =
                        project_k(&bloch, &[e0, e0 + 5.0, e0 + 6.0], &trial, &[0], 1e-10).unwrap();
                    ks.push(k);
                    hk.push(p.hamiltonian_k);
                }
            }
        }
        let hr = build_real_space_hamiltonian(lattice, mesh, &ks, &hk).unwrap();
        let mut off = 0.0_f64;
        for k in off_mesh {
            off = off.max((hr.interpolate_eigenvalues(k).unwrap()[0] - band(k)).abs());
        }
        println!("analytic band, mesh {n}^3: off-mesh max interpolation error {off:.3e} Ha");
        analytic.push(off);
    }
    assert!(
        analytic.windows(2).all(|w| w[1] < w[0]),
        "off-mesh interpolation error must decrease with the mesh: {analytic:?}"
    );
}
