//! Verification tests for PW+AO DFT+U atomic and Loewdin projector derivatives (#200, spec §§2–3).
#![allow(clippy::needless_range_loop)]

use dft_basis::PlaneWaveBasis;
use dft_geometry::Cell;
use dft_mpi::{Collective, simulate};
use dft_numerics::linalg::{ComplexMatrix, MatrixOp, gemm};
use dft_physics::hubbard::{
    self, AoChannel, HubbardError, Occupations, ProjectorKind, SINGULAR_TOLERANCE, Site,
    projectors::{atomic_orbital_columns, hubbard_columns},
};
use dft_physics::mixed_basis_distributed::owned_aug_rows_range;
use dft_physics::mixed_basis_hubbard::{
    LowdinSpectrum, SpinChannelOrbitals, atomic_orbital_columns_rows,
    atomic_orbital_momentum_gradients, atomic_orbital_position_derivative,
    atomic_orbital_strain_derivative, build_non_hermitian_a_matrix,
    check_and_hermitize_overlap_derivative, hermitianized_x_inv_a, hubbard_projector_forces_at_k,
    hubbard_projector_forces_at_k_distributed, hubbard_projector_stress_at_k,
    hubbard_projector_stress_at_k_distributed, lowdin_adjoint_matrix,
    lowdin_energy_derivative_direct, lowdin_energy_derivative_from_overlap_deriv,
    lowdin_energy_derivative_from_phi_deriv, overlap_derivative_checked,
};
use dft_units::Hartree;
use dft_upf::{Pseudopotential, parse_upf, radial::RadialEvenRule};
use num_complex::Complex64;
use std::f64::consts::PI;

/// Build a synthetic norm-conserving UPF with `PP_PSWFC` channels (`l = 0, 1, 2`)
/// normalized to unit radial norm on a mesh of `points` samples (supports odd or even counts
/// so both `Simpson3_8` and `SimpsonQuadraticEnd` can be exercised).
fn synthetic_upf(
    points: usize,
    z: f64,
    alpha_s: f64,
    alpha_p: f64,
    alpha_d: f64,
) -> Pseudopotential {
    let end = 10.0;
    let r0 = 0.012;
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|&rv| dx * (rv + r0)).collect();
    let mesh = dft_upf::radial::RadialMesh::new(r.clone(), rab.clone()).unwrap();
    let normalize = |raw: Vec<f64>| -> Vec<f64> {
        let sq: Vec<f64> = raw.iter().map(|&v| v * v).collect();
        let inv = 1.0 / mesh.integrate(&sq).unwrap().sqrt();
        raw.into_iter().map(|v| v * inv).collect()
    };
    let chi_s = normalize(
        r.iter()
            .map(|&rv| rv * (-alpha_s * rv * rv).exp())
            .collect(),
    );
    let chi_p = normalize(
        r.iter()
            .map(|&rv| rv * rv * (-alpha_p * rv * rv).exp())
            .collect(),
    );
    let chi_d = normalize(
        r.iter()
            .map(|&rv| rv * rv * rv * (-alpha_d * rv * rv).exp())
            .collect(),
    );
    let fmt = |vals: &[f64]| {
        vals.iter()
            .map(|v| format!("{v:.17e}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| {
            if rv == 0.0 {
                -4.0 * z / (1.4 * PI.sqrt())
            } else {
                -2.0 * z * libm::erf(rv / 1.4) / rv
            }
        })
        .collect();
    let beta: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv).exp()).collect();
    let rhoatom: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-0.8 * rv * rv).exp())
        .collect();
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>synthetic</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="2" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="3" number_of_proj="1" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="{end}" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="10" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_DIJ>1.0</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM>
<PP_PSWFC>
<PP_CHI.1 l="0" label="s" occupation="2">{}</PP_CHI.1>
<PP_CHI.2 l="1" label="p" occupation="2">{}</PP_CHI.2>
<PP_CHI.3 l="2" label="d" occupation="4">{}</PP_CHI.3>
</PP_PSWFC>
</UPF>"#,
        fmt(&r),
        fmt(&rab),
        fmt(&local),
        fmt(&beta),
        fmt(&rhoatom),
        fmt(&chi_s),
        fmt(&chi_p),
        fmt(&chi_d),
    );
    parse_upf(&xml).expect("parse synthetic UPF")
}

/// Apply symmetric strain `eps_{ab} = eps_{ba} = h` to `cell`: `A' = (I + eps) A`.
fn strained_cell(cell: &Cell, a: usize, b: usize, h: f64) -> Cell {
    let c = cell.lattice_columns_bohr();
    let mut d = c;
    for j in 0..3 {
        d[a][j] += h * c[b][j];
        if a != b {
            d[b][j] += h * c[a][j];
        }
    }
    Cell::from_user_rows_bohr(std::array::from_fn(|i| std::array::from_fn(|j| d[j][i]))).unwrap()
}

/// Deterministic genuinely complex orbitals with non-trivial phase/amplitude structure.
fn synthetic_complex_orbitals(n_rows: usize, n_bands: usize, seed: usize) -> ComplexMatrix {
    let mut m = ComplexMatrix::zeros(n_rows, n_bands).unwrap();
    for b in 0..n_bands {
        let mut norm2 = 0.0_f64;
        for g in 0..n_rows {
            let x = (g + 1) as f64 * (0.37 + 0.13 * b as f64) + 0.71 * seed as f64;
            let y = (g + 1) as f64 * (0.53 + 0.19 * b as f64) - 0.43 * seed as f64;
            let damp = 1.0 / (1.0 + 0.08 * g as f64);
            let z = Complex64::new(x.cos() * damp, (y.sin() + 0.3 * (x + y).cos()) * damp);
            m[(g, b)] = z;
            norm2 += z.norm_sqr();
        }
        let inv = 1.0 / norm2.sqrt();
        for z in m.column_mut(b) {
            *z *= inv;
        }
    }
    m
}

fn frobenius_norm(m: &ComplexMatrix) -> f64 {
    m.as_slice()
        .iter()
        .map(|z| z.norm_sqr())
        .sum::<f64>()
        .sqrt()
}

fn matrix_sub(a: &ComplexMatrix, b: &ComplexMatrix) -> ComplexMatrix {
    assert_eq!(a.rows(), b.rows());
    assert_eq!(a.cols(), b.cols());
    let data: Vec<Complex64> = a
        .as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(&x, &y)| x - y)
        .collect();
    ComplexMatrix::new(a.rows(), a.cols(), data).unwrap()
}

fn matrix_adjoint(a: &ComplexMatrix) -> ComplexMatrix {
    let mut out = ComplexMatrix::zeros(a.cols(), a.rows()).unwrap();
    for j in 0..a.cols() {
        for i in 0..a.rows() {
            out[(j, i)] = a[(i, j)].conj();
        }
    }
    out
}

fn matrix_commutator(a: &ComplexMatrix, b: &ComplexMatrix) -> ComplexMatrix {
    let ab = gemm(a, MatrixOp::Identity, b, MatrixOp::Identity).unwrap();
    let ba = gemm(b, MatrixOp::Identity, a, MatrixOp::Identity).unwrap();
    matrix_sub(&ab, &ba)
}

/// Evaluate exact Dudarev Hubbard energy `E_U[{n^{Is}}]` across multiple k-points at fixed
/// orbitals `psi` for the given AO channels, Hubbard indices, sites, and projector kind.
#[allow(clippy::too_many_arguments)]
fn eval_dudarev_energy_multi_k(
    bases: &[PlaneWaveBasis],
    weights_k: &[f64],
    volume_bohr3: f64,
    channels: &[AoChannel<'_>],
    hubbard_cols: &[usize],
    sites: &[Site],
    spins: usize,
    psi_per_k_spin: &[Vec<ComplexMatrix>],
    occ_per_k_spin: &[Vec<Vec<f64>>],
    kind: ProjectorKind,
    rule: RadialEvenRule,
) -> (f64, Occupations) {
    let mut n = Occupations::for_sites(spins, sites).unwrap();
    for (ik, basis) in bases.iter().enumerate() {
        let ao = atomic_orbital_columns(basis, volume_bohr3, channels, rule).unwrap();
        let proj = hubbard_columns(&ao, hubbard_cols, kind, ik).unwrap();
        let n_hub = proj.columns.cols();
        for s in 0..spins {
            let psi = &psi_per_k_spin[ik][s];
            let occs = &occ_per_k_spin[ik][s];
            let p_mat = gemm(&proj.columns, MatrixOp::Adjoint, psi, MatrixOp::Identity).unwrap();
            for (b, &f_b) in occs.iter().enumerate() {
                if f_b == 0.0 {
                    continue;
                }
                let mut p_col = vec![Complex64::default(); n_hub];
                p_col.copy_from_slice(p_mat.column(b));
                n.add_band(s, &p_col, weights_k[ik] * f_b);
            }
        }
    }
    n.hermitize();
    let e = hubbard::energy(&n, sites).unwrap().total_ha;
    (e, n)
}

/// Build an arbitrary spectral adjoint matrix `M_k` from a candidate matrix `B` in place of
/// `Herm(X_k^{-1} A_k)`: `M_tilde_{ab} = -(W^H B W)_{ab} / (s_a s_b (s_a + s_b))`.
fn lowdin_adjoint_from_candidate(
    lowdin: &LowdinSpectrum,
    candidate: &ComplexMatrix,
) -> ComplexMatrix {
    let n_ao = lowdin.dim();
    let tmp = gemm(
        &lowdin.eigenvectors,
        MatrixOp::Adjoint,
        candidate,
        MatrixOp::Identity,
    )
    .unwrap();
    let h_tilde = gemm(
        &tmp,
        MatrixOp::Identity,
        &lowdin.eigenvectors,
        MatrixOp::Identity,
    )
    .unwrap();
    let mut m_tilde = ComplexMatrix::zeros(n_ao, n_ao).unwrap();
    for b in 0..n_ao {
        let sb = lowdin.singular_values[b];
        for a in 0..n_ao {
            let sa = lowdin.singular_values[a];
            m_tilde[(a, b)] = -h_tilde[(a, b)] / (sa * sb * (sa + sb));
        }
    }
    let left = gemm(
        &lowdin.eigenvectors,
        MatrixOp::Identity,
        &m_tilde,
        MatrixOp::Identity,
    )
    .unwrap();
    gemm(
        &left,
        MatrixOp::Identity,
        &lowdin.eigenvectors,
        MatrixOp::Adjoint,
    )
    .unwrap()
}

#[test]
fn ao_columns_position_and_strain_derivatives_match_fd_and_both_radial_rules() {
    // Skewed triclinic cell with even mesh size (242) so Simpson3_8 and SimpsonQuadraticEnd differ.
    let cell =
        Cell::from_user_rows_bohr([[7.4, 0.5, 0.2], [0.3, 7.1, 0.4], [0.1, 0.2, 6.9]]).unwrap();
    let pp = synthetic_upf(242, 4.0, 0.65, 0.52, 0.44);
    let frac_pos = [[0.11, 0.23, 0.37], [0.58, 0.61, 0.19]];
    let k_frac = [0.15, -0.22, 0.31];
    let basis_ref = PlaneWaveBasis::at_k(&cell, Hartree(3.0), k_frac).unwrap();
    let vol = cell.volume_bohr3();

    let build_channels = |c: &Cell, shift: Option<(usize, usize, f64)>| -> Vec<AoChannel<'_>> {
        let mut p0 = c.fractional_to_cartesian_bohr(frac_pos[0]);
        let mut p1 = c.fractional_to_cartesian_bohr(frac_pos[1]);
        if let Some((atom, axis, delta)) = shift {
            if atom == 0 {
                p0[axis] += delta;
            } else {
                p1[axis] += delta;
            }
        }
        vec![
            AoChannel {
                atom: 0,
                position_cartesian_bohr: p0,
                potential: &pp,
                channel: 0,
                l: 0,
            },
            AoChannel {
                atom: 0,
                position_cartesian_bohr: p0,
                potential: &pp,
                channel: 1,
                l: 1,
            },
            AoChannel {
                atom: 0,
                position_cartesian_bohr: p0,
                potential: &pp,
                channel: 2,
                l: 2,
            },
            AoChannel {
                atom: 1,
                position_cartesian_bohr: p1,
                potential: &pp,
                channel: 0,
                l: 0,
            },
            AoChannel {
                atom: 1,
                position_cartesian_bohr: p1,
                potential: &pp,
                channel: 1,
                l: 1,
            },
        ]
    };

    for rule in [
        RadialEvenRule::Simpson3_8,
        RadialEvenRule::SimpsonQuadraticEnd,
    ] {
        let channels = build_channels(&cell, None);
        let phi_ref = atomic_orbital_columns(&basis_ref, vol, &channels, rule).unwrap();
        let phi_rows = atomic_orbital_columns_rows(
            &basis_ref,
            0..basis_ref.momenta().len(),
            vol,
            &channels,
            rule,
        )
        .unwrap();
        assert_eq!(phi_ref.as_slice(), phi_rows.as_slice());

        // Ionic position derivative FD check (O(h^2)).
        for atom in 0..2 {
            for axis in 0..3 {
                let dphi = atomic_orbital_position_derivative(
                    &basis_ref,
                    0..basis_ref.momenta().len(),
                    &phi_rows,
                    &channels,
                    atom,
                    axis,
                )
                .unwrap();
                let mut errs = [0.0_f64; 2];
                for (i, h) in [1e-3, 5e-4].into_iter().enumerate() {
                    let ch_p = build_channels(&cell, Some((atom, axis, h)));
                    let ch_m = build_channels(&cell, Some((atom, axis, -h)));
                    let phi_p = atomic_orbital_columns(&basis_ref, vol, &ch_p, rule).unwrap();
                    let phi_m = atomic_orbital_columns(&basis_ref, vol, &ch_m, rule).unwrap();
                    let fd = ComplexMatrix::new(
                        phi_p.rows(),
                        phi_p.cols(),
                        phi_p
                            .as_slice()
                            .iter()
                            .zip(phi_m.as_slice())
                            .map(|(&a, &b)| (a - b) / (2.0 * h))
                            .collect(),
                    )
                    .unwrap();
                    errs[i] = frobenius_norm(&matrix_sub(&dphi, &fd));
                }
                let ratio = errs[0] / errs[1];
                assert!(errs[1] < 1e-6, "pos FD err too large: {errs:?}");
                assert!(
                    (ratio - 4.0).abs() < 0.05 || errs[1] < 1e-12,
                    "pos FD not O(h^2): ratio={ratio} errs={errs:?}"
                );
            }
        }

        // Frozen-Miller strain derivative FD check for diagonal and shear components (O(h^2)).
        let d_phi_dq = atomic_orbital_momentum_gradients(&basis_ref, vol, &channels, rule).unwrap();
        for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let dphi_eps =
                atomic_orbital_strain_derivative(&basis_ref, &phi_rows, &d_phi_dq, a, b).unwrap();
            let factor = if a == b { 1.0 } else { 2.0 };
            let mut errs = [0.0_f64; 3];
            for (i, h) in [1e-3, 5e-4, 2.5e-4].into_iter().enumerate() {
                let cp = strained_cell(&cell, a, b, h);
                let cm = strained_cell(&cell, a, b, -h);
                let bp = basis_ref.in_cell_with_frozen_density(&cp, &cell).unwrap();
                let bm = basis_ref.in_cell_with_frozen_density(&cm, &cell).unwrap();
                let phi_p = atomic_orbital_columns(
                    &bp,
                    cp.volume_bohr3(),
                    &build_channels(&cp, None),
                    rule,
                )
                .unwrap();
                let phi_m = atomic_orbital_columns(
                    &bm,
                    cm.volume_bohr3(),
                    &build_channels(&cm, None),
                    rule,
                )
                .unwrap();
                let fd = ComplexMatrix::new(
                    phi_p.rows(),
                    phi_p.cols(),
                    phi_p
                        .as_slice()
                        .iter()
                        .zip(phi_m.as_slice())
                        .map(|(&x, &y)| (x - y) / (2.0 * h * factor))
                        .collect(),
                )
                .unwrap();
                errs[i] = frobenius_norm(&matrix_sub(&dphi_eps, &fd));
            }
            let ratio01 = errs[0] / errs[1];
            let ratio12 = errs[1] / errs[2];
            assert!(
                errs[2] < 5e-7,
                "strain ({a},{b}) rule={rule:?} FD err too large: {errs:?}"
            );
            assert!(
                ((ratio01 - 4.0).abs() < 0.05 && (ratio12 - 4.0).abs() < 0.05) || errs[2] < 1e-12,
                "strain ({a},{b}) rule={rule:?} FD not O(h^2): ratios=({ratio01},{ratio12}) errs={errs:?}"
            );
        }
    }
}

#[test]
fn q_zero_strain_guard_exact_volume_term_and_no_nan() {
    let cell =
        Cell::from_user_rows_bohr([[7.0, 0.3, 0.0], [0.0, 6.8, 0.2], [0.1, 0.0, 7.2]]).unwrap();
    let pp = synthetic_upf(241, 4.0, 0.60, 0.50, 0.42);
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(2.5), [0.0, 0.0, 0.0]).unwrap();
    let ig0 = basis
        .momenta()
        .iter()
        .position(|g| g.norm_squared == 0.0)
        .expect("Gamma basis must contain q == 0");
    let pos = cell.fractional_to_cartesian_bohr([0.17, 0.29, 0.41]);
    let channels = vec![
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos,
            potential: &pp,
            channel: 0,
            l: 0,
        },
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos,
            potential: &pp,
            channel: 1,
            l: 1,
        },
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos,
            potential: &pp,
            channel: 2,
            l: 2,
        },
    ];
    let vol = cell.volume_bohr3();
    let rule = RadialEvenRule::Simpson3_8;
    let phi = atomic_orbital_columns(&basis, vol, &channels, rule).unwrap();
    let d_phi_dq = atomic_orbital_momentum_gradients(&basis, vol, &channels, rule).unwrap();

    // Every entry at q == 0 must be finite; l = 0 and l = 2 have zero momentum gradient,
    // while l = 1 has the exact nonzero finite limit at q == 0.
    assert!(d_phi_dq[0][(ig0, 0)].norm() == 0.0);
    assert!(d_phi_dq[1][(ig0, 0)].norm() == 0.0);
    assert!(d_phi_dq[2][(ig0, 0)].norm() == 0.0);
    // l = 1 columns are 1 (m=-1 -> y), 2 (m=0 -> z), 3 (m=+1 -> x).
    assert!(d_phi_dq[1][(ig0, 1)].norm() > 1e-3);
    assert!(d_phi_dq[2][(ig0, 2)].norm() > 1e-3);
    assert!(d_phi_dq[0][(ig0, 3)].norm() > 1e-3);
    for col in 4..9 {
        for gamma in 0..3 {
            assert_eq!(d_phi_dq[gamma][(ig0, col)], Complex64::default());
        }
    }

    // Strain derivative at q == 0: exact -0.5 * delta_{ab} * phi(0) for l = 0, and exact 0 for l > 0.
    for a in 0..3 {
        for b in 0..3 {
            let dphi_eps = atomic_orbital_strain_derivative(&basis, &phi, &d_phi_dq, a, b).unwrap();
            let expected_s = if a == b {
                -0.5 * phi[(ig0, 0)]
            } else {
                Complex64::default()
            };
            assert!(
                (dphi_eps[(ig0, 0)] - expected_s).norm() < 1e-15,
                "q==0 l=0 strain ({a},{b}) mismatch"
            );
            if a == b {
                assert!(phi[(ig0, 0)].norm() > 1e-3, "l=0 at q==0 must be nonzero");
            }
            for col in 1..9 {
                assert_eq!(
                    dphi_eps[(ig0, col)],
                    Complex64::default(),
                    "q==0 l>0 strain ({a},{b}) col={col} must vanish"
                );
            }
        }
    }

    // Verify q==0 l=0 strain derivative matches frozen-Miller FD on the q==0 row itself.
    let h = 1e-4;
    let cp = strained_cell(&cell, 0, 0, h);
    let cm = strained_cell(&cell, 0, 0, -h);
    let bp = basis.in_cell_with_frozen_density(&cp, &cell).unwrap();
    let bm = basis.in_cell_with_frozen_density(&cm, &cell).unwrap();
    let mk_ch = |c: &Cell| {
        let p = c.fractional_to_cartesian_bohr([0.17, 0.29, 0.41]);
        vec![AoChannel {
            atom: 0,
            position_cartesian_bohr: p,
            potential: &pp,
            channel: 0,
            l: 0,
        }]
    };
    let phi_p = atomic_orbital_columns(&bp, cp.volume_bohr3(), &mk_ch(&cp), rule).unwrap();
    let phi_m = atomic_orbital_columns(&bm, cm.volume_bohr3(), &mk_ch(&cm), rule).unwrap();
    let fd_q0 = (phi_p[(ig0, 0)] - phi_m[(ig0, 0)]) / (2.0 * h);
    let dphi_00 = atomic_orbital_strain_derivative(&basis, &phi, &d_phi_dq, 0, 0).unwrap();
    assert!(
        (dphi_00[(ig0, 0)] - fd_q0).norm() < 1e-9,
        "q==0 FD mismatch: analytic={} fd={}",
        dphi_00[(ig0, 0)],
        fd_q0
    );
}

#[test]
fn complex_noncommuting_direct_adjoint_fd_and_negative_regression_tests() {
    // Skewed cell, 2 atoms (atom 0 = Hubbard p-shell + non-Hubbard s-shell; atom 1 = non-Hubbard
    // s+p ligand), 2 non-Gamma k-points with unequal weights, collinear 2-spin state, complex psi.
    // This guarantees A_k != A_k^H and [X_k^{-1}, A_k - A_k^H] != 0.
    let cell = Cell::from_user_rows_bohr([[7.2, 0.6, 0.25], [0.35, 6.9, 0.45], [0.15, 0.25, 6.7]])
        .unwrap();
    let pp_hub = synthetic_upf(241, 4.0, 0.72, 0.48, 0.40);
    let pp_lig = synthetic_upf(241, 2.0, 0.58, 0.43, 0.35);
    let frac = [[0.13, 0.21, 0.17], [0.51, 0.47, 0.44]];
    let k_points = [[0.14, -0.23, 0.31], [-0.27, 0.19, 0.11]];
    let weights_k = [0.35, 0.65];
    let rule = RadialEvenRule::Simpson3_8;
    let bases_ref: Vec<PlaneWaveBasis> = k_points
        .iter()
        .map(|&k| PlaneWaveBasis::at_k(&cell, Hartree(2.6), k).unwrap())
        .collect();

    let build_channels = |c: &Cell, shift: Option<(usize, usize, f64)>| -> Vec<AoChannel<'_>> {
        let mut p0 = c.fractional_to_cartesian_bohr(frac[0]);
        let mut p1 = c.fractional_to_cartesian_bohr(frac[1]);
        if let Some((atom, axis, delta)) = shift {
            if atom == 0 {
                p0[axis] += delta;
            } else {
                p1[axis] += delta;
            }
        }
        vec![
            // col 0: atom 0 s (non-Hubbard)
            AoChannel {
                atom: 0,
                position_cartesian_bohr: p0,
                potential: &pp_hub,
                channel: 0,
                l: 0,
            },
            // cols 1..4: atom 0 p (Hubbard site 0, U_eff = 0.22 Ha)
            AoChannel {
                atom: 0,
                position_cartesian_bohr: p0,
                potential: &pp_hub,
                channel: 1,
                l: 1,
            },
            // col 4: atom 1 s (ligand, non-Hubbard)
            AoChannel {
                atom: 1,
                position_cartesian_bohr: p1,
                potential: &pp_lig,
                channel: 0,
                l: 0,
            },
            // cols 5..8: atom 1 p (ligand, non-Hubbard)
            AoChannel {
                atom: 1,
                position_cartesian_bohr: p1,
                potential: &pp_lig,
                channel: 1,
                l: 1,
            },
        ]
    };

    let hubbard_cols = [1usize, 2, 3];
    let sites = vec![Site {
        atom: 0,
        l: 1,
        u_eff_ha: 0.22,
    }];
    let spins = 2usize;
    let psi_per_k_spin: Vec<Vec<ComplexMatrix>> = bases_ref
        .iter()
        .enumerate()
        .map(|(ik, b)| {
            (0..spins)
                .map(|s| synthetic_complex_orbitals(b.momenta().len(), 3, 17 * ik + 5 * s + 1))
                .collect()
        })
        .collect();
    let occ_per_k_spin = vec![
        vec![vec![0.92, 0.61, 0.18], vec![0.77, 0.34, 0.09]],
        vec![vec![0.85, 0.49, 0.27], vec![0.68, 0.41, 0.15]],
    ];

    let vol = cell.volume_bohr3();
    let channels_ref = build_channels(&cell, None);
    let n_ao = 8usize;

    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let (_e0, n_occ) = eval_dudarev_energy_multi_k(
            &bases_ref,
            &weights_k,
            vol,
            &channels_ref,
            &hubbard_cols,
            &sites,
            spins,
            &psi_per_k_spin,
            &occ_per_k_spin,
            kind,
            rule,
        );
        let mut v_pot = Occupations::for_sites(spins, &sites).unwrap();
        hubbard::potential(&n_occ, &sites, &mut v_pot).unwrap();

        // Sum analytic forces and stress across all k-points.
        let mut forces_an = [[0.0_f64; 3]; 2];
        let mut stress_an = [[0.0_f64; 3]; 3];
        for ik in 0..bases_ref.len() {
            let spin_chs = [
                SpinChannelOrbitals {
                    spin: 0,
                    orbitals: &psi_per_k_spin[ik][0],
                    per_spin_occupations: &occ_per_k_spin[ik][0],
                },
                SpinChannelOrbitals {
                    spin: 1,
                    orbitals: &psi_per_k_spin[ik][1],
                    per_spin_occupations: &occ_per_k_spin[ik][1],
                },
            ];
            let fk = hubbard_projector_forces_at_k(
                &bases_ref[ik],
                vol,
                &channels_ref,
                &hubbard_cols,
                kind,
                rule,
                &v_pot,
                &spin_chs,
                2,
                weights_k[ik],
                ik,
            )
            .unwrap();
            let sk = hubbard_projector_stress_at_k(
                &bases_ref[ik],
                vol,
                &channels_ref,
                &hubbard_cols,
                kind,
                rule,
                &v_pot,
                &spin_chs,
                weights_k[ik],
                ik,
            )
            .unwrap();
            for atom in 0..2 {
                for axis in 0..3 {
                    forces_an[atom][axis] += fk[atom][axis];
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    stress_an[a][b] += sk[a][b];
                }
            }
        }

        // Verify stress symmetry.
        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (stress_an[a][b] - stress_an[b][a]).abs() < 1e-15,
                    "stress tensor must be symmetric"
                );
            }
        }

        // Verify ligand force behavior: zero for Atomic, strictly nonzero for OrthoAtomic.
        let ligand_norm =
            (forces_an[1][0].powi(2) + forces_an[1][1].powi(2) + forces_an[1][2].powi(2)).sqrt();
        if kind == ProjectorKind::Atomic {
            assert_eq!(
                ligand_norm, 0.0,
                "Atomic ligand force must be identically zero"
            );
        } else {
            assert!(
                ligand_norm > 1e-4,
                "OrthoAtomic ligand force must be strictly nonzero, got {ligand_norm:e}"
            );
        }

        // 1. Two-step central FD force check for both atoms and all axes.
        for atom in 0..2 {
            for axis in 0..3 {
                let mut errs = [0.0_f64; 2];
                for (i, h) in [1e-3, 5e-4].into_iter().enumerate() {
                    let (ep, _) = eval_dudarev_energy_multi_k(
                        &bases_ref,
                        &weights_k,
                        vol,
                        &build_channels(&cell, Some((atom, axis, h))),
                        &hubbard_cols,
                        &sites,
                        spins,
                        &psi_per_k_spin,
                        &occ_per_k_spin,
                        kind,
                        rule,
                    );
                    let (em, _) = eval_dudarev_energy_multi_k(
                        &bases_ref,
                        &weights_k,
                        vol,
                        &build_channels(&cell, Some((atom, axis, -h))),
                        &hubbard_cols,
                        &sites,
                        spins,
                        &psi_per_k_spin,
                        &occ_per_k_spin,
                        kind,
                        rule,
                    );
                    let f_fd = -(ep - em) / (2.0 * h);
                    errs[i] = (forces_an[atom][axis] - f_fd).abs();
                }
                let ratio = errs[0] / errs[1];
                assert!(
                    errs[1] < 1e-8,
                    "kind={kind:?} atom={atom} axis={axis} force FD err={errs:?} F_an={}",
                    forces_an[atom][axis]
                );
                assert!(
                    (ratio - 4.0).abs() < 0.08 || errs[1] < 1e-12,
                    "kind={kind:?} atom={atom} axis={axis} force FD not O(h^2): ratio={ratio} errs={errs:?}"
                );
            }
        }

        // 2. Two-step central FD frozen-Miller stress check (diagonal and shear).
        for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)] {
            let factor = if a == b { 1.0 } else { 2.0 };
            let mut errs = [0.0_f64; 2];
            for (i, h) in [1e-3, 5e-4].into_iter().enumerate() {
                let cp = strained_cell(&cell, a, b, h);
                let cm = strained_cell(&cell, a, b, -h);
                let bp: Vec<PlaneWaveBasis> = bases_ref
                    .iter()
                    .map(|br| br.in_cell_with_frozen_density(&cp, &cell).unwrap())
                    .collect();
                let bm: Vec<PlaneWaveBasis> = bases_ref
                    .iter()
                    .map(|br| br.in_cell_with_frozen_density(&cm, &cell).unwrap())
                    .collect();
                let (ep, _) = eval_dudarev_energy_multi_k(
                    &bp,
                    &weights_k,
                    cp.volume_bohr3(),
                    &build_channels(&cp, None),
                    &hubbard_cols,
                    &sites,
                    spins,
                    &psi_per_k_spin,
                    &occ_per_k_spin,
                    kind,
                    rule,
                );
                let (em, _) = eval_dudarev_energy_multi_k(
                    &bm,
                    &weights_k,
                    cm.volume_bohr3(),
                    &build_channels(&cm, None),
                    &hubbard_cols,
                    &sites,
                    spins,
                    &psi_per_k_spin,
                    &occ_per_k_spin,
                    kind,
                    rule,
                );
                let s_fd = (ep - em) / (2.0 * h * vol * factor);
                errs[i] = (stress_an[a][b] - s_fd).abs();
            }
            let ratio = errs[0] / errs[1];
            assert!(
                errs[1] < 1e-8,
                "kind={kind:?} stress ({a},{b}) FD err={errs:?} S_an={}",
                stress_an[a][b]
            );
            assert!(
                (ratio - 4.0).abs() < 0.08 || errs[1] < 1e-12,
                "kind={kind:?} stress ({a},{b}) FD not O(h^2): ratio={ratio} errs={errs:?}"
            );
        }

        // 3. OrthoAtomic-specific direct spectral vs exact adjoint vs BOTH BROKEN formulas!
        if kind == ProjectorKind::OrthoAtomic {
            let mut total_direct_force_lig = 0.0_f64;
            let mut total_adj_do_lig = 0.0_f64;
            let mut total_adj_dphi_lig = 0.0_f64;
            let mut total_broken1_anticomm_lig = 0.0_f64;
            let mut total_broken2_flipped_lig = 0.0_f64;

            let mut total_direct_strain = 0.0_f64;
            let mut total_adj_do_strain = 0.0_f64;
            let mut total_adj_dphi_strain = 0.0_f64;
            let mut total_broken1_anticomm_strain = 0.0_f64;
            let mut total_broken2_flipped_strain = 0.0_f64;

            let mut max_nonherm_a = 0.0_f64;
            let mut max_comm_norm = 0.0_f64;

            for ik in 0..bases_ref.len() {
                let phi = atomic_orbital_columns(&bases_ref[ik], vol, &channels_ref, rule).unwrap();
                let lowdin = LowdinSpectrum::from_ao_columns(&phi, ik).unwrap();
                let c0 = gemm(
                    &lowdin.inv_sqrt,
                    MatrixOp::Identity,
                    &gemm(
                        &phi,
                        MatrixOp::Adjoint,
                        &psi_per_k_spin[ik][0],
                        MatrixOp::Identity,
                    )
                    .unwrap(),
                    MatrixOp::Identity,
                )
                .unwrap();
                let c1 = gemm(
                    &lowdin.inv_sqrt,
                    MatrixOp::Identity,
                    &gemm(
                        &phi,
                        MatrixOp::Adjoint,
                        &psi_per_k_spin[ik][1],
                        MatrixOp::Identity,
                    )
                    .unwrap(),
                    MatrixOp::Identity,
                )
                .unwrap();
                let a_k = build_non_hermitian_a_matrix(
                    &[
                        (0, &c0, &occ_per_k_spin[ik][0]),
                        (1, &c1, &occ_per_k_spin[ik][1]),
                    ],
                    &v_pot,
                    &hubbard_cols,
                    n_ao,
                )
                .unwrap();
                let a_dag = matrix_adjoint(&a_k);
                let a_diff = matrix_sub(&a_k, &a_dag);
                let nonherm = frobenius_norm(&a_diff);
                let comm = matrix_commutator(&lowdin.sqrt, &a_diff);
                let comm_norm = frobenius_norm(&comm);
                max_nonherm_a = max_nonherm_a.max(nonherm);
                max_comm_norm = max_comm_norm.max(comm_norm);

                let m_exact = lowdin_adjoint_matrix(&lowdin, &a_k).unwrap();

                // Broken formula 1: old anticommutator 1/2 (X^{-1} A + A X^{-1}) (Hermitian part in real trace).
                let x_inv_a =
                    gemm(&lowdin.sqrt, MatrixOp::Identity, &a_k, MatrixOp::Identity).unwrap();
                let a_x_inv =
                    gemm(&a_k, MatrixOp::Identity, &lowdin.sqrt, MatrixOp::Identity).unwrap();
                let anticomm_data: Vec<Complex64> = x_inv_a
                    .as_slice()
                    .iter()
                    .zip(a_x_inv.as_slice())
                    .map(|(&x, &y)| 0.5 * (x + y))
                    .collect();
                let anticomm = ComplexMatrix::new(n_ao, n_ao, anticomm_data).unwrap();
                let anticomm_dag = matrix_adjoint(&anticomm);
                let anticomm_herm = ComplexMatrix::new(
                    n_ao,
                    n_ao,
                    anticomm
                        .as_slice()
                        .iter()
                        .zip(anticomm_dag.as_slice())
                        .map(|(&x, &y)| 0.5 * (x + y))
                        .collect(),
                )
                .unwrap();
                let m_broken1 = lowdin_adjoint_from_candidate(&lowdin, &anticomm_herm);

                // Broken formula 2: flipped Herm(A X^{-1}) = 1/2 (A X^{-1} + X^{-1} A^H).
                let a_x_inv_dag = matrix_adjoint(&a_x_inv);
                let flipped_herm = ComplexMatrix::new(
                    n_ao,
                    n_ao,
                    a_x_inv
                        .as_slice()
                        .iter()
                        .zip(a_x_inv_dag.as_slice())
                        .map(|(&x, &y)| 0.5 * (x + y))
                        .collect(),
                )
                .unwrap();
                let m_broken2 = lowdin_adjoint_from_candidate(&lowdin, &flipped_herm);

                // Verify algebraic commutator error identity from spec §3.2:
                // Herm(X^{-1} A) - Herm(1/2(X^{-1} A + A X^{-1})) = 1/4 [X^{-1}, A - A^H].
                let exact_herm = hermitianized_x_inv_a(&lowdin, &a_k).unwrap();
                let diff_exact_b1 = matrix_sub(&exact_herm, &anticomm_herm);
                let quarter_comm = ComplexMatrix::new(
                    n_ao,
                    n_ao,
                    comm.as_slice().iter().map(|&z| 0.25 * z).collect(),
                )
                .unwrap();
                assert!(
                    frobenius_norm(&matrix_sub(&diff_exact_b1, &quarter_comm)) < 1e-14,
                    "commutator error identity failed"
                );

                // Rigid-translation invariance of the Loewdin term: sum_J dO/dR_{J,alpha} == 0.
                for axis in 0..3 {
                    let dp0 = atomic_orbital_position_derivative(
                        &bases_ref[ik],
                        0..bases_ref[ik].momenta().len(),
                        &phi,
                        &channels_ref,
                        0,
                        axis,
                    )
                    .unwrap();
                    let dp1 = atomic_orbital_position_derivative(
                        &bases_ref[ik],
                        0..bases_ref[ik].momenta().len(),
                        &phi,
                        &channels_ref,
                        1,
                        axis,
                    )
                    .unwrap();
                    let (do0, _) = overlap_derivative_checked(&phi, &dp0).unwrap();
                    let (do1, _) = overlap_derivative_checked(&phi, &dp1).unwrap();
                    let sum_lowdin =
                        lowdin_energy_derivative_from_overlap_deriv(weights_k[ik], &m_exact, &do0)
                            .unwrap()
                            + lowdin_energy_derivative_from_overlap_deriv(
                                weights_k[ik],
                                &m_exact,
                                &do1,
                            )
                            .unwrap();
                    assert!(
                        sum_lowdin.abs() < 1e-13,
                        "Loewdin rigid translation sum must vanish, got {sum_lowdin:e}"
                    );
                }

                // Ligand displacement along x (atom 1, axis 0):
                let dphi_lig = atomic_orbital_position_derivative(
                    &bases_ref[ik],
                    0..bases_ref[ik].momenta().len(),
                    &phi,
                    &channels_ref,
                    1,
                    0,
                )
                .unwrap();
                let (do_lig, defect_lig) = overlap_derivative_checked(&phi, &dphi_lig).unwrap();
                assert!(defect_lig < 1e-13);
                total_direct_force_lig +=
                    lowdin_energy_derivative_direct(weights_k[ik], &lowdin, &a_k, &do_lig).unwrap();
                total_adj_do_lig +=
                    lowdin_energy_derivative_from_overlap_deriv(weights_k[ik], &m_exact, &do_lig)
                        .unwrap();
                total_adj_dphi_lig += lowdin_energy_derivative_from_phi_deriv(
                    weights_k[ik],
                    &phi,
                    &m_exact,
                    &dphi_lig,
                )
                .unwrap();
                total_broken1_anticomm_lig +=
                    lowdin_energy_derivative_from_overlap_deriv(weights_k[ik], &m_broken1, &do_lig)
                        .unwrap();
                total_broken2_flipped_lig +=
                    lowdin_energy_derivative_from_overlap_deriv(weights_k[ik], &m_broken2, &do_lig)
                        .unwrap();

                // Shear strain (0, 1):
                let d_phi_dq =
                    atomic_orbital_momentum_gradients(&bases_ref[ik], vol, &channels_ref, rule)
                        .unwrap();
                let dphi_eps =
                    atomic_orbital_strain_derivative(&bases_ref[ik], &phi, &d_phi_dq, 0, 1)
                        .unwrap();
                let (do_eps, defect_eps) = overlap_derivative_checked(&phi, &dphi_eps).unwrap();
                assert!(defect_eps < 1e-13);
                total_direct_strain +=
                    lowdin_energy_derivative_direct(weights_k[ik], &lowdin, &a_k, &do_eps).unwrap();
                total_adj_do_strain +=
                    lowdin_energy_derivative_from_overlap_deriv(weights_k[ik], &m_exact, &do_eps)
                        .unwrap();
                total_adj_dphi_strain += lowdin_energy_derivative_from_phi_deriv(
                    weights_k[ik],
                    &phi,
                    &m_exact,
                    &dphi_eps,
                )
                .unwrap();
                total_broken1_anticomm_strain +=
                    lowdin_energy_derivative_from_overlap_deriv(weights_k[ik], &m_broken1, &do_eps)
                        .unwrap();
                total_broken2_flipped_strain +=
                    lowdin_energy_derivative_from_overlap_deriv(weights_k[ik], &m_broken2, &do_eps)
                        .unwrap();
            }

            // Assert the fixture is genuinely non-Hermitian and non-commuting!
            assert!(
                max_nonherm_a > 1e-3,
                "fixture must have ||A_k - A_k^H||_F > 1e-3, got {max_nonherm_a:e}"
            );
            assert!(
                max_comm_norm > 1e-3,
                "fixture must have ||[X_k^-1, A_k - A_k^H]||_F > 1e-3, got {max_comm_norm:e}"
            );

            // Exact direct vs both exact adjoint forms agree to machine precision!
            assert!(
                (total_direct_force_lig - total_adj_do_lig).abs() < 1e-14,
                "direct vs Tr[M dO] mismatch: {} vs {}",
                total_direct_force_lig,
                total_adj_do_lig
            );
            assert!(
                (total_direct_force_lig - total_adj_dphi_lig).abs() < 1e-14,
                "direct vs 4 Re Tr[(Phi M)^H dPhi] mismatch: {} vs {}",
                total_direct_force_lig,
                total_adj_dphi_lig
            );
            assert!(
                (total_direct_strain - total_adj_do_strain).abs() < 1e-14,
                "strain direct vs Tr[M dO] mismatch"
            );
            assert!(
                (total_direct_strain - total_adj_dphi_strain).abs() < 1e-14,
                "strain direct vs 4 Re Tr[(Phi M)^H dPhi] mismatch"
            );

            // EXPLICIT NEGATIVE REGRESSION ASSERTIONS (spec §3.2):
            // Both broken formulas MUST FAIL decisively on this non-commuting complex fixture,
            // with broken2 error == exact 2x broken1 error!
            let err_b1_lig = total_broken1_anticomm_lig - total_direct_force_lig;
            let err_b2_lig = total_broken2_flipped_lig - total_direct_force_lig;
            let rel_b1_lig = err_b1_lig.abs() / total_direct_force_lig.abs();
            let rel_b2_lig = err_b2_lig.abs() / total_direct_force_lig.abs();
            println!(
                "noncommuting complex fixture: ||A-A^H||_F={max_nonherm_a:.6e} ||[X^-1,A-A^H]||_F={max_comm_norm:.6e}"
            );
            println!(
                "lig Lowdin dE/dR: direct={total_direct_force_lig:.12e} adj_dO={total_adj_do_lig:.12e} adj_dPhi={total_adj_dphi_lig:.12e} broken1_err={err_b1_lig:.6e} ({:.2}%) broken2_err={err_b2_lig:.6e} ({:.2}%)",
                100.0 * rel_b1_lig,
                100.0 * rel_b2_lig
            );
            assert!(
                err_b1_lig.abs() > 1e-6 && rel_b1_lig > 1e-2,
                "broken anticommutator must FAIL on non-commuting fixture (lig err={err_b1_lig:e}, rel={rel_b1_lig:e})"
            );
            assert!(
                (err_b2_lig - 2.0 * err_b1_lig).abs() < 1e-12 * err_b2_lig.abs().max(1.0),
                "flipped Herm(A X^-1) error ({err_b2_lig:e}) must be 2x anticommutator error ({err_b1_lig:e})"
            );

            let err_b1_str = total_broken1_anticomm_strain - total_direct_strain;
            let err_b2_str = total_broken2_flipped_strain - total_direct_strain;
            let rel_b1_str = err_b1_str.abs() / total_direct_strain.abs();
            let rel_b2_str = err_b2_str.abs() / total_direct_strain.abs();
            println!(
                "strain(0,1) Lowdin dE/deps: direct={total_direct_strain:.12e} adj_dO={total_adj_do_strain:.12e} adj_dPhi={total_adj_dphi_strain:.12e} broken1_err={err_b1_str:.6e} ({:.2}%) broken2_err={err_b2_str:.6e} ({:.2}%)",
                100.0 * rel_b1_str,
                100.0 * rel_b2_str
            );
            assert!(
                err_b1_str.abs() > 1e-6 && rel_b1_str > 1e-3,
                "broken anticommutator must FAIL on non-commuting strain fixture (err={err_b1_str:e}, rel={rel_b1_str:e})"
            );
            assert!(
                (err_b2_str - 2.0 * err_b1_str).abs() < 1e-12 * err_b2_str.abs().max(1.0),
                "flipped Herm(A X^-1) strain error ({err_b2_str:e}) must be 2x anticommutator error ({err_b1_str:e})"
            );
        }
    }
}

#[test]
fn singular_overlap_fails_closed_at_and_below_tolerance() {
    // 1. Exact boundary lambda_min == SINGULAR_TOLERANCE (1e-10) and strictly below must fail closed.
    let mut o_boundary = ComplexMatrix::zeros(2, 2).unwrap();
    o_boundary[(0, 0)] = Complex64::new(SINGULAR_TOLERANCE, 0.0);
    o_boundary[(1, 1)] = Complex64::new(SINGULAR_TOLERANCE, 0.0);
    let err = LowdinSpectrum::from_overlap(&o_boundary, 3).unwrap_err();
    match err {
        HubbardError::Singular { k, min_eigenvalue } => {
            assert_eq!(k, 3);
            assert!(min_eigenvalue <= SINGULAR_TOLERANCE);
        }
        other => panic!("expected HubbardError::Singular, got {other:?}"),
    }
    let mut o_below = ComplexMatrix::zeros(2, 2).unwrap();
    o_below[(0, 0)] = Complex64::new(1.0, 0.0);
    o_below[(1, 1)] = Complex64::new(0.999 * SINGULAR_TOLERANCE, 0.0);
    assert!(matches!(
        LowdinSpectrum::from_overlap(&o_below, 5).unwrap_err(),
        HubbardError::Singular { k: 5, .. }
    ));

    // 2. Duplicate AO columns (rank-deficient overlap, lambda_min ~= 0) must fail closed
    //    in both LowdinSpectrum and high-level force/stress APIs.
    let cell =
        Cell::from_user_rows_bohr([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]]).unwrap();
    let pp = synthetic_upf(241, 4.0, 0.65, 0.50, 0.42);
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(2.0), [0.1, 0.2, 0.3]).unwrap();
    let pos = cell.fractional_to_cartesian_bohr([0.2, 0.3, 0.4]);
    // Two identical channels on the same position => linearly dependent AO set!
    let channels = vec![
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos,
            potential: &pp,
            channel: 0,
            l: 0,
        },
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos,
            potential: &pp,
            channel: 0,
            l: 0,
        },
    ];
    let sites = vec![Site {
        atom: 0,
        l: 0,
        u_eff_ha: 0.2,
    }];
    let mut v = Occupations::for_sites(1, &sites).unwrap();
    v.block_mut(0, 0)[0] = Complex64::new(0.1, 0.0);
    let psi = synthetic_complex_orbitals(basis.momenta().len(), 1, 9);
    let spin_chs = [SpinChannelOrbitals {
        spin: 0,
        orbitals: &psi,
        per_spin_occupations: &[0.5],
    }];

    let f_err = hubbard_projector_forces_at_k(
        &basis,
        cell.volume_bohr3(),
        &channels,
        &[0],
        ProjectorKind::OrthoAtomic,
        RadialEvenRule::Simpson3_8,
        &v,
        &spin_chs,
        1,
        1.0,
        2,
    )
    .unwrap_err();
    assert!(
        matches!(f_err, HubbardError::Singular { k: 2, .. }),
        "expected Singular for duplicate AO force, got {f_err:?}"
    );

    let s_err = hubbard_projector_stress_at_k(
        &basis,
        cell.volume_bohr3(),
        &channels,
        &[0],
        ProjectorKind::OrthoAtomic,
        RadialEvenRule::Simpson3_8,
        &v,
        &spin_chs,
        1.0,
        4,
    )
    .unwrap_err();
    assert!(
        matches!(s_err, HubbardError::Singular { k: 4, .. }),
        "expected Singular for duplicate AO stress, got {s_err:?}"
    );

    // 3. Strictly above SINGULAR_TOLERANCE succeeds.
    let mut o_ok = ComplexMatrix::zeros(2, 2).unwrap();
    o_ok[(0, 0)] = Complex64::new(1.0, 0.0);
    o_ok[(1, 1)] = Complex64::new(10.0 * SINGULAR_TOLERANCE, 0.0);
    assert!(LowdinSpectrum::from_overlap(&o_ok, 0).is_ok());
}

#[test]
fn anti_hermitian_defect_check_safe_at_zero_and_rejects_broken_d_overlap() {
    // 1. ||dO||_F == 0 must succeed with exact 0.0 defect (no 0/0 NaN).
    let mut zero = ComplexMatrix::zeros(3, 3).unwrap();
    let defect = check_and_hermitize_overlap_derivative(&mut zero).unwrap();
    assert_eq!(defect, 0.0);

    // 2. Clean Hermitian matrix with tiny numerical asymmetry (< 1e-10) succeeds and is Hermitized.
    let mut almost_herm = ComplexMatrix::zeros(2, 2).unwrap();
    almost_herm[(0, 0)] = Complex64::new(1.2, 1e-14);
    almost_herm[(1, 1)] = Complex64::new(0.9, -2e-14);
    almost_herm[(0, 1)] = Complex64::new(0.3, 0.4);
    almost_herm[(1, 0)] = Complex64::new(0.3, -0.4 + 1e-13);
    let d_small = check_and_hermitize_overlap_derivative(&mut almost_herm).unwrap();
    assert!(d_small > 0.0 && d_small < 1e-10);
    assert_eq!(almost_herm[(0, 0)].im, 0.0);
    assert_eq!(almost_herm[(0, 1)], almost_herm[(1, 0)].conj());

    // 3. Large anti-Hermitian defect (> 1e-10) fails closed.
    let mut bad = ComplexMatrix::zeros(2, 2).unwrap();
    bad[(0, 0)] = Complex64::new(1.0, 0.0);
    bad[(1, 1)] = Complex64::new(1.0, 0.0);
    bad[(0, 1)] = Complex64::new(0.2, 0.3);
    bad[(1, 0)] = Complex64::new(-0.2, 0.3);
    let err = check_and_hermitize_overlap_derivative(&mut bad).unwrap_err();
    assert!(matches!(err, HubbardError::Numerical(_)));
}

#[test]
fn zero_potential_v_gives_identically_zero_forces_and_stress() {
    let cell =
        Cell::from_user_rows_bohr([[7.1, 0.4, 0.1], [0.2, 6.9, 0.3], [0.1, 0.2, 6.8]]).unwrap();
    let pp = synthetic_upf(241, 4.0, 0.65, 0.50, 0.42);
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(2.2), [0.12, -0.18, 0.25]).unwrap();
    let pos0 = cell.fractional_to_cartesian_bohr([0.15, 0.25, 0.35]);
    let pos1 = cell.fractional_to_cartesian_bohr([0.62, 0.54, 0.48]);
    let channels = vec![
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos0,
            potential: &pp,
            channel: 1,
            l: 1,
        },
        AoChannel {
            atom: 1,
            position_cartesian_bohr: pos1,
            potential: &pp,
            channel: 0,
            l: 0,
        },
    ];
    let sites = vec![Site {
        atom: 0,
        l: 1,
        u_eff_ha: 0.0,
    }];
    let v_zero = Occupations::for_sites(1, &sites).unwrap();
    let psi = synthetic_complex_orbitals(basis.momenta().len(), 2, 42);
    let spin_chs = [SpinChannelOrbitals {
        spin: 0,
        orbitals: &psi,
        per_spin_occupations: &[0.9, 0.4],
    }];

    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let f = hubbard_projector_forces_at_k(
            &basis,
            cell.volume_bohr3(),
            &channels,
            &[0, 1, 2],
            kind,
            RadialEvenRule::Simpson3_8,
            &v_zero,
            &spin_chs,
            2,
            1.0,
            0,
        )
        .unwrap();
        let s = hubbard_projector_stress_at_k(
            &basis,
            cell.volume_bohr3(),
            &channels,
            &[0, 1, 2],
            kind,
            RadialEvenRule::Simpson3_8,
            &v_zero,
            &spin_chs,
            1.0,
            0,
        )
        .unwrap();
        assert_eq!(f, vec![[0.0; 3]; 2]);
        assert_eq!(s, [[0.0; 3]; 3]);
    }
}

#[test]
fn distributed_aug_range_parity_matches_serial_for_atomic_and_ortho_atomic() {
    let cell =
        Cell::from_user_rows_bohr([[7.2, 0.5, 0.2], [0.3, 7.0, 0.4], [0.1, 0.2, 6.8]]).unwrap();
    let pp = synthetic_upf(241, 4.0, 0.65, 0.50, 0.42);
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(2.4), [0.17, -0.21, 0.29]).unwrap();
    let vol = cell.volume_bohr3();
    let pos0 = cell.fractional_to_cartesian_bohr([0.14, 0.22, 0.19]);
    let pos1 = cell.fractional_to_cartesian_bohr([0.55, 0.49, 0.43]);
    let channels = vec![
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos0,
            potential: &pp,
            channel: 0,
            l: 0,
        },
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos0,
            potential: &pp,
            channel: 1,
            l: 1,
        },
        AoChannel {
            atom: 1,
            position_cartesian_bohr: pos1,
            potential: &pp,
            channel: 0,
            l: 0,
        },
        AoChannel {
            atom: 1,
            position_cartesian_bohr: pos1,
            potential: &pp,
            channel: 1,
            l: 1,
        },
    ];
    let hubbard_cols = [1usize, 2, 3];
    let sites = vec![Site {
        atom: 0,
        l: 1,
        u_eff_ha: 0.24,
    }];
    let psi = synthetic_complex_orbitals(basis.momenta().len(), 3, 77);
    let occs = [0.88, 0.53, 0.21];
    let rule = RadialEvenRule::Simpson3_8;

    for kind in [ProjectorKind::Atomic, ProjectorKind::OrthoAtomic] {
        let (_e0, n_occ) = eval_dudarev_energy_multi_k(
            std::slice::from_ref(&basis),
            &[0.75],
            vol,
            &channels,
            &hubbard_cols,
            &sites,
            1,
            &[vec![psi.clone()]],
            &[vec![occs.to_vec()]],
            kind,
            rule,
        );
        let mut v_pot = Occupations::for_sites(1, &sites).unwrap();
        hubbard::potential(&n_occ, &sites, &mut v_pot).unwrap();

        let spin_chs = [SpinChannelOrbitals {
            spin: 0,
            orbitals: &psi,
            per_spin_occupations: &occs,
        }];
        let f_serial = hubbard_projector_forces_at_k(
            &basis,
            vol,
            &channels,
            &hubbard_cols,
            kind,
            rule,
            &v_pot,
            &spin_chs,
            2,
            0.75,
            0,
        )
        .unwrap();
        let s_serial = hubbard_projector_stress_at_k(
            &basis,
            vol,
            &channels,
            &hubbard_cols,
            kind,
            rule,
            &v_pot,
            &spin_chs,
            0.75,
            0,
        )
        .unwrap();

        for ranks in [2usize, 3, 4] {
            let results = simulate(ranks, |comm| {
                let aug_range =
                    owned_aug_rows_range(basis.momenta().len(), comm.rank(), comm.size());
                let f_dist = hubbard_projector_forces_at_k_distributed(
                    comm,
                    &basis,
                    aug_range.clone(),
                    vol,
                    &channels,
                    &hubbard_cols,
                    kind,
                    rule,
                    &v_pot,
                    &spin_chs,
                    2,
                    0.75,
                    0,
                )
                .unwrap();
                let s_dist = hubbard_projector_stress_at_k_distributed(
                    comm,
                    &basis,
                    aug_range,
                    vol,
                    &channels,
                    &hubbard_cols,
                    kind,
                    rule,
                    &v_pot,
                    &spin_chs,
                    0.75,
                    0,
                )
                .unwrap();
                (f_dist, s_dist)
            });
            for (rank, (f_dist, s_dist)) in results.iter().enumerate() {
                for atom in 0..2 {
                    for axis in 0..3 {
                        let diff = (f_dist[atom][axis] - f_serial[atom][axis]).abs();
                        assert!(
                            diff < 1e-13,
                            "kind={kind:?} ranks={ranks} rank={rank} force mismatch {diff:e}"
                        );
                    }
                }
                for a in 0..3 {
                    for b in 0..3 {
                        let diff = (s_dist[a][b] - s_serial[a][b]).abs();
                        assert!(
                            diff < 1e-13,
                            "kind={kind:?} ranks={ranks} rank={rank} stress mismatch {diff:e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn complex_non_gamma_lowdin_conjugation_negative_regression() {
    let cell =
        Cell::from_user_rows_bohr([[6.1, 0.45, -0.25], [0.22, 5.8, 0.35], [-0.18, 0.27, 6.2]])
            .unwrap();
    let vol = cell.volume_bohr3();
    let pp_m = synthetic_upf(241, 4.0, 0.65, 0.90, 1.15);
    let pp_o = synthetic_upf(241, 2.0, 0.80, 0.72, 1.00);
    let pos_m = cell.fractional_to_cartesian_bohr([0.08, 0.13, 0.05]);
    let pos_o = cell.fractional_to_cartesian_bohr([0.52, 0.44, 0.56]);
    let channels = vec![
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos_m,
            potential: &pp_m,
            channel: 0,
            l: 0,
        },
        AoChannel {
            atom: 0,
            position_cartesian_bohr: pos_m,
            potential: &pp_m,
            channel: 2,
            l: 2,
        },
        AoChannel {
            atom: 1,
            position_cartesian_bohr: pos_o,
            potential: &pp_o,
            channel: 0,
            l: 0,
        },
        AoChannel {
            atom: 1,
            position_cartesian_bohr: pos_o,
            potential: &pp_o,
            channel: 1,
            l: 1,
        },
    ];
    let hubbard_cols: Vec<usize> = (1..6).collect();
    let sites = vec![Site {
        atom: 0,
        l: 2,
        u_eff_ha: 0.20,
    }];
    let rule = RadialEvenRule::Simpson3_8;
    let basis = PlaneWaveBasis::at_k(&cell, Hartree(3.5), [0.17, -0.23, 0.11]).unwrap();
    let phi = atomic_orbital_columns(&basis, vol, &channels, rule).unwrap();
    let n_rows = phi.rows();
    let n_ao = phi.cols();
    assert!(
        phi.as_slice().iter().any(|z| z.im.abs() > 1e-2),
        "non-Gamma Phi must have nontrivial imaginary parts"
    );

    let lowdin = LowdinSpectrum::from_ao_columns(&phi, 0).unwrap();
    let psi = synthetic_complex_orbitals(n_rows, 4, 37);
    let occ = vec![0.95, 0.85, 0.45, 0.15];
    let phi_hub = hubbard_columns(&phi, &hubbard_cols, ProjectorKind::OrthoAtomic, 0)
        .unwrap()
        .columns;
    let mut n_occ = Occupations::for_sites(1, &sites).unwrap();
    let proj_psi = gemm(&phi_hub, MatrixOp::Adjoint, &psi, MatrixOp::Identity).unwrap();
    for b in 0..occ.len() {
        n_occ.add_band(0, proj_psi.column(b), occ[b]);
    }
    n_occ.hermitize();
    let mut v_pot = Occupations::for_sites(1, &sites).unwrap();
    hubbard::potential(&n_occ, &sites, &mut v_pot).unwrap();
    let c_full = gemm(
        &lowdin.inv_sqrt,
        MatrixOp::Identity,
        &gemm(&phi, MatrixOp::Adjoint, &psi, MatrixOp::Identity).unwrap(),
        MatrixOp::Identity,
    )
    .unwrap();
    let a_k = build_non_hermitian_a_matrix(&[(0, &c_full, &occ)], &v_pot, &hubbard_cols, n_ao)
        .unwrap();
    let m_exact = lowdin_adjoint_matrix(&lowdin, &a_k).unwrap();

    // Exact Hermitian contraction vs non-conjugate (dropped `.conj()`) contraction on ligand displacement.
    let dphi = atomic_orbital_position_derivative(&basis, 0..n_rows, &phi, &channels, 1, 0)
        .unwrap();
    let (do_exact, defect) = overlap_derivative_checked(&phi, &dphi).unwrap();
    assert!(defect < 1e-13);
    let exact_direct = lowdin_energy_derivative_direct(1.0, &lowdin, &a_k, &do_exact).unwrap();
    let exact_adj_do =
        lowdin_energy_derivative_from_overlap_deriv(1.0, &m_exact, &do_exact).unwrap();
    let exact_adj_dphi =
        lowdin_energy_derivative_from_phi_deriv(1.0, &phi, &m_exact, &dphi).unwrap();
    assert!((exact_direct - exact_adj_do).abs() < 1e-14);
    assert!((exact_direct - exact_adj_dphi).abs() < 1e-14);

    // Broken contraction dropping complex conjugation: 4 Re sum_{g,a} (Phi M)_{g,a} * dPhi_{g,a}
    // instead of 4 Re sum_{g,a} conj((Phi M)_{g,a}) * dPhi_{g,a}.
    let phi_m = gemm(&phi, MatrixOp::Identity, &m_exact, MatrixOp::Identity).unwrap();
    let mut broken_unconj = 0.0_f64;
    for col in 0..n_ao {
        let pm_col = phi_m.column(col);
        let dp_col = dphi.column(col);
        for row in 0..n_rows {
            broken_unconj += 4.0 * (pm_col[row] * dp_col[row]).re;
        }
    }
    let err_unconj = (broken_unconj - exact_direct).abs();
    let rel_unconj = err_unconj / exact_direct.abs().max(1e-12);
    assert!(
        err_unconj > 1e-5 && rel_unconj > 1e-2,
        "dropping complex conjugate must fail decisively on non-Gamma fixture: exact={exact_direct:e}, broken={broken_unconj:e}, err={err_unconj:e}, rel={rel_unconj:e}"
    );
}
