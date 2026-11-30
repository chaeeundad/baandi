//! DFTU-1 level-1 gates on the physics kernels (design 11.1 items 2-8; ADR
//! 0065). Synthetic data and a synthetic in-memory UPF only (no real
//! element). Caps were fixed in the design before measurement.
//!
//! `cargo test -p dft-physics --test hubbard -- --nocapture`
#![allow(clippy::needless_range_loop, clippy::type_complexity)]
use dft_basis::PlaneWaveBasis;
use dft_geometry::Cell;
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm, hermitian_eigh};
use dft_physics::hubbard::{
    self, AoChannel, HubbardOperator, Occupations, PlaneWaveProjectors, ProjectorKind, Site,
    Symmetrizer, SymmetryAction, projectors, rotation,
};
use dft_units::Hartree;
use num_complex::Complex64 as C;
use std::f64::consts::PI;

/// Deterministic xorshift generator (tests only).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2. - 1.
    }
    fn c(&mut self) -> C {
        C::new(self.next(), self.next())
    }
}
fn hermitian(rng: &mut Rng, d: usize) -> Vec<C> {
    let mut m = vec![C::default(); d * d];
    for i in 0..d {
        m[i * d + i] = C::new(rng.next(), 0.);
        for j in i + 1..d {
            let z = rng.c();
            m[i * d + j] = z;
            m[j * d + i] = z.conj();
        }
    }
    m
}
fn to_matrix(b: &[C], d: usize) -> ComplexMatrix {
    let mut m = ComplexMatrix::zeros(d, d).unwrap();
    for i in 0..d {
        for j in 0..d {
            m[(i, j)] = b[i * d + j];
        }
    }
    m
}
fn from_matrix(m: &ComplexMatrix) -> Vec<C> {
    let d = m.rows();
    let mut b = vec![C::default(); d * d];
    for i in 0..d {
        for j in 0..d {
            b[i * d + j] = m[(i, j)];
        }
    }
    b
}
/// Random unitary from the eigenvectors of a random Hermitian matrix.
fn unitary(rng: &mut Rng, d: usize) -> ComplexMatrix {
    hermitian_eigh(&to_matrix(&hermitian(rng, d), d)).unwrap().1
}
/// Random Hermitian n with eigenvalues in [0, 1].
fn physical(rng: &mut Rng, d: usize) -> Vec<C> {
    let q = unitary(rng, d);
    let mut diag = ComplexMatrix::zeros(d, d).unwrap();
    for i in 0..d {
        diag[(i, i)] = C::new(0.5 + 0.5 * rng.next(), 0.);
    }
    let t = gemm(&q, MatrixOp::Identity, &diag, MatrixOp::Identity).unwrap();
    from_matrix(&gemm(&t, MatrixOp::Identity, &q, MatrixOp::Adjoint).unwrap())
}
fn sites() -> Vec<Site> {
    vec![
        Site {
            atom: 0,
            l: 2,
            u_eff_ha: 0.22,
        },
        Site {
            atom: 1,
            l: 1,
            u_eff_ha: 0.1,
        },
        Site {
            atom: 2,
            l: 3,
            u_eff_ha: 0.05,
        },
    ]
}
fn random_occupations(rng: &mut Rng, spins: usize, sites: &[Site]) -> Occupations {
    let mut n = Occupations::for_sites(spins, sites).unwrap();
    for s in 0..spins {
        for (i, site) in sites.iter().enumerate() {
            n.block_mut(s, i)
                .copy_from_slice(&physical(rng, site.dim()));
        }
    }
    n.hermitize();
    n
}
fn random_direction(rng: &mut Rng, spins: usize, sites: &[Site]) -> Occupations {
    let mut n = Occupations::for_sites(spins, sites).unwrap();
    for s in 0..spins {
        for (i, site) in sites.iter().enumerate() {
            n.block_mut(s, i)
                .copy_from_slice(&hermitian(rng, site.dim()));
        }
    }
    n
}
fn axpy(n: &Occupations, h: f64, d: &Occupations) -> Occupations {
    let mut out = n.clone();
    for (a, b) in out.as_mut_slice().iter_mut().zip(d.as_slice()) {
        *a += h * b;
    }
    out
}

#[test]
fn energy_potential_exact_derivative_and_remainder() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let sites = sites();
    let mut worst_fd = 0_f64;
    let mut worst_expansion = 0_f64;
    for spins in [1, 2] {
        for _ in 0..6 {
            let n = random_occupations(&mut rng, spins, &sites);
            let delta = random_direction(&mut rng, spins, &sites);
            let mut v = Occupations::for_sites(spins, &sites).unwrap();
            hubbard::potential(&n, &sites, &mut v).unwrap();
            let slope = hubbard::trace_product(&v, &delta).unwrap();
            for h in [1e-3, 5e-4, 2.5e-4] {
                let ep = hubbard::energy(&axpy(&n, h, &delta), &sites)
                    .unwrap()
                    .total_ha;
                let em = hubbard::energy(&axpy(&n, -h, &delta), &sites)
                    .unwrap()
                    .total_ha;
                worst_fd = worst_fd.max(((ep - em) / (2. * h) - slope).abs());
            }
            // Exact expansion E(n+D) = E(n) + Re Tr[V D] + R_U(n, n+D).
            let moved = axpy(&n, 1., &delta);
            let lhs = hubbard::energy(&moved, &sites).unwrap().total_ha;
            let rhs = hubbard::energy(&n, &sites).unwrap().total_ha
                + slope
                + hubbard::remainder(&n, &moved, &sites).unwrap();
            worst_expansion = worst_expansion.max((lhs - rhs).abs());
        }
    }
    println!(
        "E_U central FD vs Re Tr[V Delta]: max {worst_fd:.3e} Ha; exact expansion {worst_expansion:.3e} Ha"
    );
    assert!(worst_fd <= 1e-10, "FD {worst_fd:e}");
    assert!(worst_expansion <= 1e-12, "expansion {worst_expansion:e}");
}

#[test]
fn diagonal_fixtures_and_nonnegativity() {
    // Stage-oracle fixtures: diagonal n = (0, 0.25, 0.5, 1) in a p+s shell.
    let sites = vec![
        Site {
            atom: 0,
            l: 1,
            u_eff_ha: 0.2,
        },
        Site {
            atom: 1,
            l: 0,
            u_eff_ha: 0.1,
        },
    ];
    let n = Occupations::isotropic(2, &[3, 1], &[0., 1., 0.75, 0.5]).unwrap();
    let mut n2 = n.clone();
    // Spin 0, site 0: diag(0, 0.25, 0.5) instead of isotropic zero.
    n2.block_mut(0, 0)[4] = C::new(0.25, 0.);
    n2.block_mut(0, 0)[8] = C::new(0.5, 0.);
    let e = hubbard::energy(&n2, &sites).unwrap();
    // 0.1 [0.25*0.75 + 0.5*0.5] + 0.05*0 + 0.1*3*(0.25*0.75) + 0.05*0.25
    let expected = 0.1 * (0.1875 + 0.25) + 0.05 * 0. + 0.1 * 3. * 0.1875 + 0.05 * 0.25;
    assert!(
        (e.total_ha - expected).abs() <= 1e-15,
        "{} vs {expected}",
        e.total_ha
    );
    let mut rng = Rng(7);
    for _ in 0..20 {
        let n = random_occupations(&mut rng, 2, &self::sites());
        assert!(hubbard::energy(&n, &self::sites()).unwrap().total_ha >= -1e-15);
    }
}

#[test]
fn unitary_invariance_and_covariance() {
    let mut rng = Rng(42);
    let sites = sites();
    let mut worst_e = 0_f64;
    let mut worst_v = 0_f64;
    for spins in [1, 2] {
        let n = random_occupations(&mut rng, spins, &sites);
        let mut rotated = n.clone();
        let mut qs = Vec::new();
        for s in 0..spins {
            for (i, site) in sites.iter().enumerate() {
                let d = site.dim();
                let q = unitary(&mut rng, d);
                let t = gemm(
                    &q,
                    MatrixOp::Identity,
                    &to_matrix(n.block(s, i), d),
                    MatrixOp::Identity,
                )
                .unwrap();
                let r = gemm(&t, MatrixOp::Identity, &q, MatrixOp::Adjoint).unwrap();
                rotated.block_mut(s, i).copy_from_slice(&from_matrix(&r));
                qs.push(q);
            }
        }
        let e0 = hubbard::energy(&n, &sites).unwrap().total_ha;
        let e1 = hubbard::energy(&rotated, &sites).unwrap().total_ha;
        worst_e = worst_e.max((e0 - e1).abs());
        let mut v0 = n.clone();
        let mut v1 = n.clone();
        hubbard::potential(&n, &sites, &mut v0).unwrap();
        hubbard::potential(&rotated, &sites, &mut v1).unwrap();
        let mut q_iter = qs.iter();
        for s in 0..spins {
            for (i, site) in sites.iter().enumerate() {
                let d = site.dim();
                let q = q_iter.next().unwrap();
                let t = gemm(
                    q,
                    MatrixOp::Identity,
                    &to_matrix(v0.block(s, i), d),
                    MatrixOp::Identity,
                )
                .unwrap();
                let r = from_matrix(&gemm(&t, MatrixOp::Identity, q, MatrixOp::Adjoint).unwrap());
                for (a, b) in r.iter().zip(v1.block(s, i)) {
                    worst_v = worst_v.max((a - b).norm());
                }
            }
        }
    }
    println!("unitary invariance: |dE| {worst_e:.3e} Ha, ||V(QnQ^H) - Q V Q^H|| {worst_v:.3e} Ha");
    assert!(worst_e <= 1e-12 && worst_v <= 1e-12);
}

fn rotation_about(axis: [f64; 3], angle: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [x, y, z] = axis.map(|v| v / n);
    let (s, c) = angle.sin_cos();
    let t = 1. - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}
fn mul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

#[test]
fn real_harmonic_rotations_are_orthogonal_homomorphic_and_exact() {
    let r1 = rotation_about([0.3, -0.5, 0.8], 0.7);
    let r2 = rotation_about([-0.2, 0.9, 0.1], 2.1);
    let mut improper = r1;
    for row in &mut improper {
        for v in row.iter_mut() {
            *v = -*v;
        }
    }
    let mut worst_orth = 0_f64;
    let mut worst_hom = 0_f64;
    let mut worst_action = 0_f64;
    for l in 0..=3 {
        let d = 2 * l + 1;
        let identity =
            rotation::real_harmonic_rotation(l, &[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
                .unwrap();
        for i in 0..d {
            for j in 0..d {
                assert_eq!(
                    identity[i * d + j].to_bits(),
                    if i == j { 1_f64 } else { 0. }.to_bits()
                );
            }
        }
        for r in [&r1, &r2, &improper] {
            let m = rotation::real_harmonic_rotation(l, r).unwrap();
            for i in 0..d {
                for j in 0..d {
                    let dot: f64 = (0..d).map(|k| m[i * d + k] * m[j * d + k]).sum();
                    worst_orth = worst_orth.max((dot - if i == j { 1. } else { 0. }).abs());
                }
            }
            // Y(R r) = D Y(r) at a generic direction.
            let v = [0.31, -0.72, 0.44];
            let rv: [f64; 3] = std::array::from_fn(|i| (0..3).map(|k| r[i][k] * v[k]).sum());
            for (i, mi) in (-(l as isize)..=l as isize).enumerate() {
                let lhs = dft_upf::radial::real_spherical_harmonic(l, mi, rv).unwrap();
                let rhs: f64 = (-(l as isize)..=l as isize)
                    .enumerate()
                    .map(|(j, mj)| {
                        m[i * d + j] * dft_upf::radial::real_spherical_harmonic(l, mj, v).unwrap()
                    })
                    .sum();
                worst_action = worst_action.max((lhs - rhs).abs());
            }
        }
        let a = rotation::real_harmonic_rotation(l, &r1).unwrap();
        let b = rotation::real_harmonic_rotation(l, &r2).unwrap();
        let ab = rotation::real_harmonic_rotation(l, &mul3(&r1, &r2)).unwrap();
        for i in 0..d {
            for j in 0..d {
                let prod: f64 = (0..d).map(|k| a[i * d + k] * b[k * d + j]).sum();
                worst_hom = worst_hom.max((prod - ab[i * d + j]).abs());
            }
        }
    }
    println!(
        "D^l: orthogonality {worst_orth:.3e}, homomorphism {worst_hom:.3e}, Y(Rr)=D Y(r) {worst_action:.3e}"
    );
    assert!(worst_orth <= 1e-13 && worst_hom <= 1e-13 && worst_action <= 1e-13);
}

#[test]
fn symmetrizer_is_an_idempotent_invariant_projection() {
    // Two atoms swapped by a C4 about z (and the identity, C2, C4^3): a
    // group of order 4 with atom permutation; one d and one p shell each.
    let sites = vec![
        Site {
            atom: 0,
            l: 2,
            u_eff_ha: 0.2,
        },
        Site {
            atom: 0,
            l: 1,
            u_eff_ha: 0.1,
        },
        Site {
            atom: 1,
            l: 2,
            u_eff_ha: 0.2,
        },
        Site {
            atom: 1,
            l: 1,
            u_eff_ha: 0.1,
        },
    ];
    let actions: Vec<_> = (0..4)
        .map(|k| SymmetryAction {
            rotation_cartesian: if k == 0 {
                [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
            } else {
                rotation_about([0., 0., 1.], PI / 2. * k as f64)
            },
            atom_image: if k % 2 == 0 { vec![0, 1] } else { vec![1, 0] },
        })
        .collect();
    let mut sym = Symmetrizer::new(&sites, &actions).unwrap();
    let mut rng = Rng(99);
    let mut n = random_occupations(&mut rng, 2, &sites);
    let e_before = hubbard::energy(&n, &sites).unwrap().total_ha;
    sym.apply(&mut n, false).unwrap();
    let once = n.clone();
    let defect = sym.apply(&mut n, false).unwrap();
    println!(
        "symmetrizer idempotence defect {defect:.3e}; E before {e_before:.6} after {:.6}",
        hubbard::energy(&n, &sites).unwrap().total_ha
    );
    assert!(defect <= 1e-14);
    // Invariance: n^{S(I)} = D n^I D^T for every operation.
    for a in &actions {
        for (i, s) in sites.iter().enumerate() {
            let j = sites
                .iter()
                .position(|t| t.atom == a.atom_image[s.atom] && t.l == s.l)
                .unwrap();
            let d = s.dim();
            let rot = rotation::real_harmonic_rotation(s.l, &a.rotation_cartesian).unwrap();
            for spin in 0..2 {
                let src = once.block(spin, i);
                for p in 0..d {
                    for q in 0..d {
                        let mut v = C::default();
                        for x in 0..d {
                            for y in 0..d {
                                v += rot[p * d + x] * src[x * d + y] * rot[q * d + y];
                            }
                        }
                        assert!((v - once.block(spin, j)[p * d + q]).norm() <= 1e-13);
                    }
                }
            }
        }
    }
    // Time reversal leaves a real symmetric matrix.
    sym.apply(&mut n, true).unwrap();
    assert_eq!(n.max_imag(), 0.);
}

#[test]
fn pack_unpack_and_metric_weights() {
    let mut rng = Rng(5);
    let sites = sites();
    for spins in [1, 2] {
        let n = random_occupations(&mut rng, spins, &sites);
        let mut packed = vec![C::default(); n.parameter_count()];
        n.pack(&mut packed).unwrap();
        let mut back = Occupations::for_sites(spins, &sites).unwrap();
        back.unpack(&packed).unwrap();
        assert_eq!(back, n);
        let w = n.parameter_weights(&sites, 2.).unwrap();
        let norm: f64 = packed.iter().zip(&w).map(|(z, w)| w * z.norm_sqr()).sum();
        let zero = Occupations::for_sites(spins, &sites).unwrap();
        let expected = -4. * hubbard::remainder(&zero, &n, &sites).unwrap();
        assert!(
            (norm - expected).abs() <= 1e-13 * expected,
            "{norm} vs {expected}"
        );
    }
}

// ---- projectors, occupations, operator on a synthetic UPF ----

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}
/// Synthetic NC dataset (Gaussian ion, no projectors) with normalized s, p,
/// d atomic orbitals `N r^(l+1) exp(-a r^2)`. Never a real element.
pub fn synthetic_upf() -> dft_upf::Pseudopotential {
    let points = 401;
    let (end, r0) = (12.0_f64, 0.02);
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let (z, rc) = (4.0, 0.9);
    let local: Vec<f64> = r
        .iter()
        .map(|r| {
            if *r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * libm::erf(r / rc) / r
            }
        })
        .collect();
    let chi = |l: i32, a: f64| -> Vec<f64> {
        r.iter()
            .map(|r| r.powi(l + 1) * (-a * r * r).exp())
            .collect()
    };
    let text = |w: &[Vec<f64>]| {
        format!(
            r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC, no real data.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PW" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="3" number_of_proj="0" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM><PP_PSWFC><PP_CHI.1 l="0" label="4S" occupation="1">{}</PP_CHI.1><PP_CHI.2 l="1" label="4P" occupation="0">{}</PP_CHI.2><PP_CHI.3 l="2" label="3D" occupation="3">{}</PP_CHI.3></PP_PSWFC></UPF>"#,
            array(&r),
            array(&rab),
            array(&local),
            array(&vec![0.; points]),
            array(&w[0]),
            array(&w[1]),
            array(&w[2])
        )
    };
    let raw = vec![chi(0, 0.6), chi(1, 0.5), chi(2, 0.9)];
    let pp = dft_upf::parse_upf(&text(&raw)).unwrap();
    let normalized: Vec<Vec<f64>> = raw
        .iter()
        .enumerate()
        .map(|(c, v)| {
            let n = projectors::radial_norm_squared(&pp, c).unwrap();
            v.iter().map(|x| x / n.sqrt()).collect()
        })
        .collect();
    dft_upf::parse_upf(&text(&normalized)).unwrap()
}
fn cell() -> Cell {
    Cell::from_user_rows_bohr([[7.0, 0., 0.], [0.9, 6.6, 0.], [0.4, 0.5, 7.4]]).unwrap()
}
/// AO set: atom 0 (s, p, d) and atom 1 (s, p, d); Hubbard d on both.
fn ao_setup<'a>(
    cell: &Cell,
    pp: &'a dft_upf::Pseudopotential,
) -> (Vec<AoChannel<'a>>, Vec<usize>, Vec<Site>) {
    let positions = [[0.1, 0.2, 0.15], [0.55, 0.45, 0.6]];
    let mut channels = Vec::new();
    for (atom, f) in positions.iter().enumerate() {
        for (channel, l) in [(0, 0), (1, 1), (2, 2)] {
            channels.push(AoChannel {
                atom,
                position_cartesian_bohr: cell.fractional_to_cartesian_bohr(*f),
                potential: pp,
                channel,
                l,
            });
        }
    }
    // Columns: atom 0 s(0) p(1..4) d(4..9); atom 1 s(9) p(10..13) d(13..18).
    let hubbard: Vec<usize> = (4..9).chain(13..18).collect();
    let sites = vec![
        Site {
            atom: 0,
            l: 2,
            u_eff_ha: 0.2,
        },
        Site {
            atom: 1,
            l: 2,
            u_eff_ha: 0.15,
        },
    ];
    (channels, hubbard, sites)
}
/// Orthonormal random "bands" in the plane-wave space (QR of random columns).
fn random_orbitals(rng: &mut Rng, rows: usize, bands: usize) -> ComplexMatrix {
    let mut x = ComplexMatrix::zeros(rows, bands).unwrap();
    for v in x.as_mut_slice() {
        *v = rng.c();
    }
    loewdin(x)
}
/// Symmetric orthonormalization of the columns of `x`.
fn loewdin(x: ComplexMatrix) -> ComplexMatrix {
    let bands = x.cols();
    let s = gemm(&x, MatrixOp::Adjoint, &x, MatrixOp::Identity).unwrap();
    let (lambda, w) = hermitian_eigh(&s).unwrap();
    let mut scaled = w.clone();
    for j in 0..bands {
        for i in 0..bands {
            scaled[(i, j)] = w[(i, j)] / lambda[j].sqrt();
        }
    }
    gemm(&x, MatrixOp::Identity, &scaled, MatrixOp::Identity).unwrap()
}

#[test]
fn ortho_atomic_projectors_bound_occupations_and_are_gauge_invariant() {
    let pp = synthetic_upf();
    let cell = cell();
    let (channels, hubbard_cols, sites) = ao_setup(&cell, &pp);
    for (c, ch) in channels.iter().enumerate().take(3) {
        projectors::validate_hubbard_channel(ch.potential, ch.channel, &format!("channel {c}"))
            .unwrap();
    }
    let mut rng = Rng(2024);
    let mut worst_orth = 0_f64;
    let mut eig_range = (f64::INFINITY, f64::NEG_INFINITY);
    let mut worst_gauge = 0_f64;
    let mut atomic_excursion = 0_f64;
    for k in [[0., 0., 0.], [0.25, -0.125, 0.375]] {
        let basis = PlaneWaveBasis::at_k(&cell, Hartree(6.0), k).unwrap();
        let ao = projectors::atomic_orbital_columns(
            &basis,
            cell.volume_bohr3(),
            &channels,
            Default::default(),
        )
        .unwrap();
        let ortho =
            projectors::hubbard_columns(&ao, &hubbard_cols, ProjectorKind::OrthoAtomic, 0).unwrap();
        worst_orth = worst_orth.max(ortho.orthonormality_defect);
        assert!(ortho.min_overlap_eigenvalue > 1e-3);
        let atomic =
            projectors::hubbard_columns(&ao, &hubbard_cols, ProjectorKind::Atomic, 0).unwrap();
        // Bands: the ten Hubbard projectors plus random columns, orthonormalized,
        // so the occupied set nearly saturates the shell (eigenvalues near 1).
        let bands = 24;
        let r = random_orbitals(&mut rng, ao.rows(), bands);
        let mut x0 = ComplexMatrix::zeros(ao.rows(), bands).unwrap();
        for b in 0..bands {
            if b < 10 {
                x0.column_mut(b).copy_from_slice(ortho.columns.column(b));
            } else {
                x0.column_mut(b).copy_from_slice(r.column(b));
            }
        }
        let x = loewdin(x0);
        let f: Vec<f64> = (0..bands)
            .map(|b| if b < 10 { 1. } else { 0.5 * (1. + rng.next()) })
            .collect();
        for (cols, is_ortho) in [(&ortho, true), (&atomic, false)] {
            let space = PlaneWaveProjectors::new(cols.columns.clone()).unwrap();
            let mut n = Occupations::for_sites(2, &sites).unwrap();
            let mut p = vec![C::default(); 10];
            for b in 0..bands {
                use hubbard::ProjectorSpace;
                space.project_column(x.column(b), &mut p);
                n.add_band(0, &p, f[b]);
                n.add_band(1, &p, 1.);
            }
            n.hermitize();
            for s in 0..2 {
                for i in 0..2 {
                    let (e, _) = n.eigen(s, i).unwrap();
                    if is_ortho {
                        eig_range.0 = eig_range.0.min(e[0]);
                        eig_range.1 = eig_range.1.max(e[e.len() - 1]);
                    } else {
                        atomic_excursion = atomic_excursion.max(-e[0]).max(e[e.len() - 1] - 1.);
                    }
                }
            }
            // Gauge: random phases on every band and a unitary rotation inside
            // the fully occupied set (bands 0..10, f = 1) leave n unchanged.
            let q = unitary(&mut rng, 10);
            let mut y = x.clone();
            let mut block = ComplexMatrix::zeros(x.rows(), 10).unwrap();
            for b in 0..10 {
                block.column_mut(b).copy_from_slice(x.column(b));
            }
            let rotated = gemm(&block, MatrixOp::Identity, &q, MatrixOp::Identity).unwrap();
            for b in 0..bands {
                let phase = C::from_polar(1., PI * rng.next());
                let src = if b < 10 {
                    rotated.column(b).to_vec()
                } else {
                    x.column(b).to_vec()
                };
                for (t, s) in y.column_mut(b).iter_mut().zip(src) {
                    *t = s * phase;
                }
            }
            let mut m = Occupations::for_sites(2, &sites).unwrap();
            for b in 0..bands {
                use hubbard::ProjectorSpace;
                space.project_column(y.column(b), &mut p);
                m.add_band(0, &p, f[b]);
                m.add_band(1, &p, 1.);
            }
            m.hermitize();
            worst_gauge = worst_gauge.max(m.max_abs_difference(&n).unwrap());
        }
    }
    println!(
        "ortho-atomic: orthonormality {worst_orth:.3e}, n eigenvalues [{:.3e}, 1 + {:.3e}]; atomic excursion {atomic_excursion:.3e}; gauge {worst_gauge:.3e}",
        eig_range.0,
        eig_range.1 - 1.
    );
    assert!(worst_orth <= 1e-12);
    assert!(eig_range.0 >= -1e-12 && eig_range.1 <= 1. + 1e-12);
    assert!(worst_gauge <= 1e-12);
}

#[test]
fn operator_hermitian_block_band_and_expectation_agree() {
    let pp = synthetic_upf();
    let cell = cell();
    let (channels, hubbard_cols, sites) = ao_setup(&cell, &pp);
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(6.0), [0.125, 0.25, -0.375]).unwrap();
    let ao = projectors::atomic_orbital_columns(
        &basis,
        cell.volume_bohr3(),
        &channels,
        Default::default(),
    )
    .unwrap();
    let cols =
        projectors::hubbard_columns(&ao, &hubbard_cols, ProjectorKind::OrthoAtomic, 0).unwrap();
    let mut rng = Rng(77);
    let n = random_occupations(&mut rng, 2, &sites);
    let mut v = n.clone();
    hubbard::potential(&n, &sites, &mut v).unwrap();
    let dims: Vec<usize> = sites.iter().map(Site::dim).collect();
    let mut op =
        HubbardOperator::new(PlaneWaveProjectors::new(cols.columns).unwrap(), &dims, 8).unwrap();
    op.set_coupling(&v, 1).unwrap();
    let rows = ao.rows();
    let x = random_orbitals(&mut rng, rows, 6);
    let mut y = ComplexMatrix::zeros(rows, 6).unwrap();
    op.apply_into(&x, &mut y).unwrap();
    let scale = y.as_slice().iter().map(|z| z.norm()).fold(0., f64::max);
    let mut worst_block = 0_f64;
    for b in 0..6 {
        let mut yb = vec![C::default(); rows];
        op.apply_band_into(x.column(b), &mut yb).unwrap();
        for (a, c) in yb.iter().zip(y.column(b)) {
            worst_block = worst_block.max((a - c).norm() / scale);
        }
    }
    // Hermiticity <x_i|V y_j> = <V x_i|y_j>.
    let xy = gemm(&x, MatrixOp::Adjoint, &y, MatrixOp::Identity).unwrap();
    let mut worst_herm = 0_f64;
    let hscale = xy.as_slice().iter().map(|z| z.norm()).fold(0., f64::max);
    for i in 0..6 {
        for j in 0..6 {
            worst_herm = worst_herm.max((xy[(i, j)] - xy[(j, i)].conj()).norm() / hscale);
        }
    }
    let mut e = vec![0.; 6];
    op.expectation_values(&x, &mut e).unwrap();
    let worst_exp = (0..6)
        .map(|b| (e[b] - xy[(b, b)].re).abs() / hscale)
        .fold(0., f64::max);
    println!(
        "operator: block vs band {worst_block:.3e}, Hermiticity {worst_herm:.3e}, expectation {worst_exp:.3e} (relative)"
    );
    assert!(worst_block <= 1e-13 && worst_herm <= 1e-13 && worst_exp <= 1e-13);
    // U_eff = 0 through the operator: the added term is exactly zero.
    let zero_sites: Vec<Site> = sites
        .iter()
        .map(|s| Site {
            u_eff_ha: 0.,
            ..s.clone()
        })
        .collect();
    hubbard::potential(&n, &zero_sites, &mut v).unwrap();
    op.set_coupling(&v, 0).unwrap();
    let mut z = ComplexMatrix::zeros(rows, 6).unwrap();
    op.apply_into(&x, &mut z).unwrap();
    assert!(z.as_slice().iter().all(|v| v.re == 0. && v.im == 0.));
}

/// Gate 11.1 item 5 at frozen orbitals: central FD of `E_U(n[psi + h dpsi])`
/// against `2 w f Re <dpsi|V_U|psi>`, steps 1e-3, 5e-4, 2.5e-4.
#[test]
fn orbital_derivative_matches_operator() {
    let pp = synthetic_upf();
    let cell = cell();
    let (channels, hubbard_cols, sites) = ao_setup(&cell, &pp);
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(6.0), [0., 0.25, 0.]).unwrap();
    let ao = projectors::atomic_orbital_columns(
        &basis,
        cell.volume_bohr3(),
        &channels,
        Default::default(),
    )
    .unwrap();
    let cols =
        projectors::hubbard_columns(&ao, &hubbard_cols, ProjectorKind::OrthoAtomic, 0).unwrap();
    let space = PlaneWaveProjectors::new(cols.columns.clone()).unwrap();
    let mut rng = Rng(3);
    let rows = ao.rows();
    let x = random_orbitals(&mut rng, rows, 8);
    let f: Vec<f64> = (0..8).map(|b| 0.3 + 0.08 * b as f64).collect();
    let w = 0.75;
    // Unit-norm direction (the step h is then a step in orbital norm).
    let raw: Vec<C> = (0..rows).map(|_| rng.c()).collect();
    let norm = raw.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let dpsi: Vec<C> = raw.iter().map(|z| z / norm).collect();
    let target = 3;
    let occupations = |shift: f64| {
        use hubbard::ProjectorSpace;
        let mut n = Occupations::for_sites(2, &sites).unwrap();
        let mut p = vec![C::default(); 10];
        for b in 0..8 {
            let col: Vec<C> = if b == target {
                x.column(b)
                    .iter()
                    .zip(&dpsi)
                    .map(|(a, d)| a + shift * d)
                    .collect()
            } else {
                x.column(b).to_vec()
            };
            space.project_column(&col, &mut p);
            n.add_band(0, &p, w * f[b]);
        }
        n
    };
    let n0 = occupations(0.);
    let mut v = n0.clone();
    hubbard::potential(&n0, &sites, &mut v).unwrap();
    let dims: Vec<usize> = sites.iter().map(Site::dim).collect();
    let mut op = HubbardOperator::new(space.clone(), &dims, 8).unwrap();
    op.set_coupling(&v, 0).unwrap();
    let mut vpsi = vec![C::default(); rows];
    op.apply_band_into(x.column(target), &mut vpsi).unwrap();
    let analytic: f64 = 2.
        * w
        * f[target]
        * dpsi
            .iter()
            .zip(&vpsi)
            .map(|(d, v)| (d.conj() * v).re)
            .sum::<f64>();
    let mut errors = Vec::new();
    for h in [1e-3, 5e-4, 2.5e-4] {
        let ep = hubbard::energy(&occupations(h), &sites).unwrap().total_ha;
        let em = hubbard::energy(&occupations(-h), &sites).unwrap().total_ha;
        errors.push(((ep - em) / (2. * h) - analytic).abs() / analytic.abs());
    }
    println!("orbital FD relative errors {errors:?} (analytic {analytic:.6e} Ha)");
    assert!(errors[2] <= 1e-9, "{errors:?}");
    assert!(errors[1] < errors[0] && errors[2] < errors[1] || errors[2] <= 1e-11);
}

// ---- independent matrix oracle fixture (design 11.1 item 2) ----

fn json_c(z: &[C]) -> String {
    let v: Vec<String> = z
        .iter()
        .map(|z| format!("[{:?}, {:?}]", z.re, z.im))
        .collect();
    format!("[{}]", v.join(", "))
}
/// Householder unitary `I - 2 v v^H / |v|^2` (plain arithmetic, portable bits).
fn householder(rng: &mut Rng, d: usize) -> Vec<C> {
    let v: Vec<C> = (0..d).map(|_| rng.c()).collect();
    let norm2: f64 = v.iter().map(|z| z.norm_sqr()).sum();
    let mut q = vec![C::default(); d * d];
    for i in 0..d {
        for j in 0..d {
            q[i * d + j] = if i == j { C::new(1., 0.) } else { C::default() }
                - 2. * v[i] * v[j].conj() / norm2;
        }
    }
    q
}
/// Fixture cases: (spins, sites, n_in, bands as (spin, weight, projections)).
fn oracle_cases() -> Vec<(usize, Vec<Site>, Occupations, Vec<(usize, f64, Vec<C>)>)> {
    let mut rng = Rng(0x0dd_f00d);
    let mut cases = Vec::new();
    // (a) Diagonal stage-oracle fixtures n = diag(0, 0.25, 0.5, 1) (f shell
    // padded with the same values) for U_eff = 0, 0.1, 0.2 Ha; no bands.
    for u in [0., 0.1, 0.2] {
        let sites = vec![
            Site {
                atom: 0,
                l: 2,
                u_eff_ha: u,
            },
            Site {
                atom: 1,
                l: 1,
                u_eff_ha: u,
            },
        ];
        let mut n = Occupations::for_sites(2, &sites).unwrap();
        let diag = [0., 0.25, 0.5, 1., 0.25];
        for s in 0..2 {
            for (i, site) in sites.iter().enumerate() {
                let d = site.dim();
                for m in 0..d {
                    n.block_mut(s, i)[m * d + m] = C::new(diag[(m + s) % 5], 0.);
                }
            }
        }
        cases.push((2, sites, n, Vec::new()));
    }
    // (b) Random Hermitian n_in with eigenvalues in [0, 1] (Householder
    // rotations of diagonal matrices) and random band projections.
    for spins in [1, 2] {
        let sites = vec![
            Site {
                atom: 0,
                l: 2,
                u_eff_ha: 0.22,
            },
            Site {
                atom: 1,
                l: 0,
                u_eff_ha: 0.05,
            },
            Site {
                atom: 1,
                l: 3,
                u_eff_ha: 0.13,
            },
        ];
        let mut n = Occupations::for_sites(spins, &sites).unwrap();
        for s in 0..spins {
            for (i, site) in sites.iter().enumerate() {
                let d = site.dim();
                let q = householder(&mut rng, d);
                let lambda: Vec<f64> = (0..d).map(|_| 0.5 + 0.5 * rng.next()).collect();
                let b = n.block_mut(s, i);
                for a in 0..d {
                    for c in 0..d {
                        let mut v = C::default();
                        for m in 0..d {
                            v += q[a * d + m] * lambda[m] * q[c * d + m].conj();
                        }
                        b[a * d + c] = v;
                    }
                }
            }
        }
        n.hermitize();
        let columns = n.columns();
        let mut bands = Vec::new();
        for kpoint in 0..3 {
            let wk = [0.5, 0.25, 0.25][kpoint];
            for s in 0..spins {
                for b in 0..4 {
                    let f = [1., 1., 0.6, 0.1][b];
                    let p: Vec<C> = (0..columns).map(|_| 0.4 * rng.c()).collect();
                    bands.push((s, wk * f, p));
                }
            }
        }
        cases.push((spins, sites, n, bands));
    }
    cases
}
fn oracle_fixture_text() -> String {
    let mut out = String::from(
        "{\n  \"schema\": \"baandi.hubbard_oracle.v1\",\n  \"note\": \"Generated by crates/dft-physics/tests/hubbard.rs (oracle_fixture_is_current); inputs and BAANDI outputs for scripts/oracles/hubbard_matrix.py. Blocks row-major per (spin, site), spin major; one spin block = unpolarized per-spin storage counted twice.\",\n  \"cases\": [\n",
    );
    let cases = oracle_cases();
    for (c, (spins, sites, n_in, bands)) in cases.iter().enumerate() {
        let mut n_out = Occupations::for_sites(*spins, sites).unwrap();
        for (s, w, p) in bands {
            n_out.add_band(*s, p, *w);
        }
        n_out.hermitize();
        let mut v_in = n_in.clone();
        hubbard::potential(n_in, sites, &mut v_in).unwrap();
        let mut v_out = n_out.clone();
        hubbard::potential(&n_out, sites, &mut v_out).unwrap();
        let site_text: Vec<String> = sites
            .iter()
            .map(|s| format!("{{\"l\": {}, \"u_eff_ha\": {:?}}}", s.l, s.u_eff_ha))
            .collect();
        let band_text: Vec<String> = bands
            .iter()
            .map(|(s, w, p)| format!("{{\"spin\": {s}, \"weight\": {w:?}, \"p\": {}}}", json_c(p)))
            .collect();
        out.push_str(&format!(
            "    {{\n      \"spins\": {spins},\n      \"sites\": [{}],\n      \"n_in\": {},\n      \"bands\": [{}],\n      \"baandi\": {{\n        \"n_out\": {},\n        \"energy_in_ha\": {:?},\n        \"energy_out_ha\": {:?},\n        \"potential_in\": {},\n        \"potential_out\": {},\n        \"trace_v_in_n_out_ha\": {:?},\n        \"remainder_ha\": {:?},\n        \"u_derivative_out\": [{}]\n      }}\n    }}{}\n",
            site_text.join(", "),
            json_c(n_in.as_slice()),
            band_text.join(", "),
            json_c(n_out.as_slice()),
            hubbard::energy(n_in, sites).unwrap().total_ha,
            hubbard::energy(&n_out, sites).unwrap().total_ha,
            json_c(v_in.as_slice()),
            json_c(v_out.as_slice()),
            hubbard::trace_product(&v_in, &n_out).unwrap(),
            hubbard::remainder(n_in, &n_out, sites).unwrap(),
            hubbard::u_derivative(&n_out, sites)
                .unwrap()
                .iter()
                .map(|v| format!("{v:?}"))
                .collect::<Vec<_>>()
                .join(", "),
            if c + 1 == cases.len() { "" } else { "," }
        ));
    }
    out.push_str("  ]\n}\n");
    out
}
/// The committed fixture equals what this code produces today (plain IEEE
/// arithmetic only, so the bits are portable). Regenerate with
/// `BAANDI_WRITE_HUBBARD_FIXTURE=1 cargo test -p dft-physics --test hubbard oracle_fixture`.
/// The independent check is `python3 -I scripts/oracles/hubbard_matrix.py`.
#[test]
fn oracle_fixture_is_current() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/reference/hubbard/oracle_fixture.json");
    let text = oracle_fixture_text();
    if std::env::var_os("BAANDI_WRITE_HUBBARD_FIXTURE").is_some() {
        std::fs::write(&path, &text).unwrap();
    }
    let stored =
        std::fs::read_to_string(&path).expect("fixture missing: regenerate (see doc comment)");
    assert!(
        stored == text,
        "tests/reference/hubbard/oracle_fixture.json is stale; regenerate (see doc comment) and rerun the Python oracle"
    );
}
