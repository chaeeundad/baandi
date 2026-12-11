//! Transport T2 (Deferred Item B) basis-invariant degenerate-subspace kernel
//! verification and independent Bernstein certificate stress suite.
//!
//! Covers:
//! 1. Basis-rotation invariance gate (Deferred Item B Entry/Exit Gate 1):
//!    random Haar-like unitary rotations `U in U(d)` (`d = 2, 3, 4`) applied to
//!    non-commuting Hermitian velocity matrices `V_a -> U^H V_a U` confirm `W`,
//!    `L_0, L_1, L_2`, `sigma/tau`, `S`, and `kappa_e/tau` are invariant to
//!    `<= 1e-12` relative error across both `accumulate_subspace_onsager` and
//!    `solve_subspace_crta`, while naive diagonal velocity sums drift by O(1).
//! 2. Multi-band warped-valence analytic model (3-band Luttinger-Kohn `p`-manifold,
//!    mirroring rocksalt MgO O `2p` `[100]`/`[111]` degenerate doublets + `Gamma`
//!    triplet): verifies gauge-dependent diagonal sums break both invariance and
//!    cubic isotropy under eigenbasis rotation while `subspace_velocity_trace_tensor`
//!    and `solve_subspace_crta` stay exact to `<= 1e-12`.
//! 3. Diagonal reduction: on diagonal velocity matrices (`d = 1..=4`), `W` matches
//!    `sum_m v_{m,a} v_{m,b}` to `< 1e-15` and subspace moments match T1
//!    `accumulate_moments_from_pairs` to `< 1e-15`.
//! 4. Fail-closed non-Hermitian, dimension, asymmetric, and non-finite rejection,
//!    detailed audit diagnostics, plus clean PSD boundary handling.
//! 5. Strict preservation of T1 fail-closed `PointStatus::DegenerateStates`
//!    default guards across both direct and `TricubicHermiteGrid` paths.
//! 6. Defense-in-depth ascending nodal eigenvalue validation in
//!    `TricubicHermiteGrid::from_uniform_mesh`.
//! 7. Independent Bernstein certificate stress suite:
//!    - Off-midpoint, off-subgrid-sample (`t* = 1/12`, missed by every `sub = 12`
//!      midpoint node and far from cell midpoint `0.5`) active band crossing and
//!      top-band headroom dip rejected fail-closed.
//!    - Thermally inactive deep interior crossing still certifies `Ok`.
//!    - Tight budget exhaustion fails closed rather than returning `Ok`.

use dft_numerics::linalg::ComplexMatrix;
use dft_response::Complex64;
use dft_response::transport::{
    CrossingCertBudget, OnsagerSolutionAu, PointStatus, SubspaceClusterTerm, TransportPointConfig,
    TricubicHermiteGrid, accumulate_moments_from_pairs, accumulate_subspace_onsager,
    evaluate_transport_point_au, from_band_data, minus_df_de_au, solve_onsager_moments,
    solve_subspace_crta, subspace_velocity_trace_tensor, subspace_velocity_trace_tensor_detailed,
};
use dft_units::{
    HARTREE_IN_EV, SIGMA_OVER_TAU_AU_TO_SI, T_KAPPA_OVER_TAU_AU_TO_SI, kelvin_to_hartree,
};
use std::f64::consts::PI;

/// Deterministic splitmix64 PRNG for 100% reproducible unitary rotation tests.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

/// Generate a deterministic Haar-like unitary matrix `U in U(d)` via two-pass
/// modified Gram-Schmidt on a random complex matrix, asserting `U^H U = I` and
/// `U U^H = I` to `< 1e-14`.
fn random_unitary(d: usize, rng: &mut SplitMix64) -> ComplexMatrix {
    let mut u = ComplexMatrix::zeros(d, d).unwrap();
    for j in 0..d {
        for i in 0..d {
            u[(i, j)] = Complex64::new(rng.next_signed(), rng.next_signed());
        }
    }
    for j in 0..d {
        for _ in 0..2 {
            for k in 0..j {
                let mut dot = Complex64::new(0.0, 0.0);
                for i in 0..d {
                    dot += u[(i, k)].conj() * u[(i, j)];
                }
                for i in 0..d {
                    let uk = u[(i, k)];
                    u[(i, j)] -= dot * uk;
                }
            }
        }
        let mut norm_sq = 0.0_f64;
        for i in 0..d {
            norm_sq += u[(i, j)].norm_sqr();
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        for i in 0..d {
            u[(i, j)] *= inv_norm;
        }
    }
    for a in 0..d {
        for b in 0..d {
            let mut uhu = Complex64::new(0.0, 0.0);
            let mut uuh = Complex64::new(0.0, 0.0);
            for i in 0..d {
                uhu += u[(i, a)].conj() * u[(i, b)];
                uuh += u[(a, i)] * u[(b, i)].conj();
            }
            let delta = if a == b { 1.0 } else { 0.0 };
            assert!((uhu - Complex64::new(delta, 0.0)).norm() < 1e-14);
            assert!((uuh - Complex64::new(delta, 0.0)).norm() < 1e-14);
        }
    }
    u
}

/// Generate a deterministic Hermitian `d x d` matrix with nontrivial complex
/// off-diagonal couplings.
fn random_hermitian(d: usize, rng: &mut SplitMix64) -> ComplexMatrix {
    let mut h = ComplexMatrix::zeros(d, d).unwrap();
    for i in 0..d {
        h[(i, i)] = Complex64::new(rng.next_signed(), 0.0);
        for j in (i + 1)..d {
            let z = Complex64::new(rng.next_signed(), rng.next_signed());
            h[(i, j)] = z;
            h[(j, i)] = z.conj();
        }
    }
    h
}

/// Compute `U^H V U` for square `d x d` complex matrices.
fn unitary_rotate(u: &ComplexMatrix, v: &ComplexMatrix) -> ComplexMatrix {
    let d = v.rows();
    let mut vu = ComplexMatrix::zeros(d, d).unwrap();
    for i in 0..d {
        for j in 0..d {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..d {
                acc += v[(i, k)] * u[(k, j)];
            }
            vu[(i, j)] = acc;
        }
    }
    let mut out = ComplexMatrix::zeros(d, d).unwrap();
    for i in 0..d {
        for j in 0..d {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..d {
                acc += u[(k, i)].conj() * vu[(k, j)];
            }
            out[(i, j)] = acc;
        }
    }
    out
}

/// Project a `3 x 3` Cartesian velocity matrix `V_a` into a `d`-dimensional
/// orthonormal basis `Q` (`3 x d`): `Q^H V_a Q`.
fn project_3x3_into_basis(q: &[[f64; 3]], v: &[[f64; 3]; 3]) -> ComplexMatrix {
    let d = q.len();
    let mut out = ComplexMatrix::zeros(d, d).unwrap();
    for m in 0..d {
        for n in 0..d {
            let mut acc = 0.0_f64;
            for i in 0..3 {
                for j in 0..3 {
                    acc += q[m][i] * v[i][j] * q[n][j];
                }
            }
            out[(m, n)] = Complex64::new(acc, 0.0);
        }
    }
    out
}

fn mat3_max_rel_err(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    let mut max_diff = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            max_diff = max_diff.max((a[i][j] - b[i][j]).abs());
            scale = scale.max(a[i][j].abs()).max(b[i][j].abs());
        }
    }
    max_diff / scale.max(1e-30)
}

fn naive_diag_velocity_tensor(v_sub: &[ComplexMatrix; 3]) -> [[f64; 3]; 3] {
    let d = v_sub[0].rows();
    let mut out = [[0.0_f64; 3]; 3];
    for m in 0..d {
        for a in 0..3 {
            for b in 0..3 {
                out[a][b] += v_sub[a][(m, m)].re * v_sub[b][(m, m)].re;
            }
        }
    }
    out
}

type Mat3 = [[f64; 3]; 3];

fn solution_to_si(sol: &OnsagerSolutionAu, temp_k: f64) -> (Mat3, Mat3, Mat3) {
    let mut sigma = [[0.0; 3]; 3];
    let mut seebeck = [[0.0; 3]; 3];
    let mut kappa = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            sigma[i][j] = sol.moments.l0[i][j] * SIGMA_OVER_TAU_AU_TO_SI;
            seebeck[i][j] = -(sol.x_ha[i][j] * HARTREE_IN_EV) / temp_k;
            kappa[i][j] = (sol.schur_k_au[i][j] * T_KAPPA_OVER_TAU_AU_TO_SI) / temp_k;
        }
    }
    (sigma, seebeck, kappa)
}

#[test]
fn subspace_velocity_trace_unitary_invariance_gate_d2_d3_d4() {
    let temp_k = 300.0;
    let kbt_ha = kelvin_to_hartree(temp_k);
    let mu_ha = 0.05;
    let volume_bohr3 = 128.0;
    let prefactor = 2.0 / volume_bohr3;

    // Test d = 2 ([111]/[100] doublets), d = 3 (O 2p Gamma triplet), and d = 4 (quartet).
    for d in [2usize, 3usize, 4usize] {
        let mut rng = SplitMix64(0x185_0000_0000 + d as u64);

        let cluster_deltas_kt = [-1.8, -0.4, 0.7, 1.5, 2.3];
        let cluster_weights = [0.15, 0.25, 0.20, 0.25, 0.15];
        let clusters: Vec<SubspaceClusterTerm> = cluster_deltas_kt
            .iter()
            .zip(cluster_weights.iter())
            .map(|(&dkt, &wk)| SubspaceClusterTerm {
                energy_ha: mu_ha + dkt * kbt_ha,
                k_weight: wk,
                velocity_matrices: [
                    random_hermitian(d, &mut rng),
                    random_hermitian(d, &mut rng),
                    random_hermitian(d, &mut rng),
                ],
            })
            .collect();

        // Reference unrotated solution via solve_subspace_crta (squared-trace Schur)
        // AND cross-check against accumulate_subspace_onsager + solve_onsager_moments.
        let ref_sol = solve_subspace_crta(&clusters, volume_bohr3, mu_ha, kbt_ha, 1e-12)
            .expect("solve_subspace_crta")
            .expect("L_0 must be SPD");
        let mut ref_w_list = Vec::with_capacity(clusters.len());
        let mut ref_terms = Vec::with_capacity(clusters.len());
        for c in &clusters {
            let diag =
                subspace_velocity_trace_tensor_detailed(&c.velocity_matrices).expect("detailed W");
            assert_eq!(diag.dimension, d);
            assert!(diag.max_hermiticity_err_au < 1e-15);
            assert!(diag.max_trace_imag_au < 1e-14);
            assert!(diag.min_eigenvalue_au >= -1e-14);
            let delta = c.energy_ha - mu_ha;
            let wt = c.k_weight * minus_df_de_au(delta, kbt_ha);
            ref_w_list.push(diag.tensor);
            ref_terms.push((diag.tensor, delta, wt));
        }
        let ref_moments_direct =
            accumulate_subspace_onsager(&ref_terms, prefactor).expect("direct moments");
        let ref_sol_direct = solve_onsager_moments(ref_moments_direct, 1e-12)
            .expect("direct solve")
            .expect("SPD");
        assert!(
            mat3_max_rel_err(&ref_sol.schur_k_au, &ref_sol_direct.schur_k_au) < 1e-13,
            "squared-trace Schur must match L_2 - L_1 X"
        );
        assert!(
            ref_sol.schur_min_eigenvalue_au > 0.0,
            "d={d}: expected strictly positive Schur complement for multi-energy manifold"
        );

        let (ref_sigma, ref_seebeck, ref_kappa) = solution_to_si(&ref_sol, temp_k);
        let mut max_naive_diag_drift = 0.0_f64;

        // Apply 20 independent random unitary rotations U_c in U(d) per cluster.
        for trial in 0..20 {
            let mut rot_clusters = Vec::with_capacity(clusters.len());
            for (c_idx, c) in clusters.iter().enumerate() {
                let u = random_unitary(d, &mut rng);
                let v_rot = [
                    unitary_rotate(&u, &c.velocity_matrices[0]),
                    unitary_rotate(&u, &c.velocity_matrices[1]),
                    unitary_rotate(&u, &c.velocity_matrices[2]),
                ];
                let w_rot = subspace_velocity_trace_tensor(&v_rot)
                    .expect("rotated Hermitian subspace trace");
                let w_rel = mat3_max_rel_err(&w_rot, &ref_w_list[c_idx]);
                assert!(
                    w_rel <= 1e-12,
                    "d={d} trial={trial} cluster={c_idx}: W relative error {w_rel:.3e} > 1e-12"
                );

                let naive_ref = naive_diag_velocity_tensor(&c.velocity_matrices);
                let naive_rot = naive_diag_velocity_tensor(&v_rot);
                max_naive_diag_drift =
                    max_naive_diag_drift.max(mat3_max_rel_err(&naive_ref, &naive_rot));

                rot_clusters.push(SubspaceClusterTerm {
                    energy_ha: c.energy_ha,
                    k_weight: c.k_weight,
                    velocity_matrices: v_rot,
                });
            }

            let rot_sol = solve_subspace_crta(&rot_clusters, volume_bohr3, mu_ha, kbt_ha, 1e-12)
                .expect("rot solve_subspace_crta")
                .expect("rotated L_0 must remain SPD");
            let (rot_sigma, rot_seebeck, rot_kappa) = solution_to_si(&rot_sol, temp_k);
            let l0_err = mat3_max_rel_err(&rot_sol.moments.l0, &ref_sol.moments.l0);
            let l1_err = mat3_max_rel_err(&rot_sol.moments.l1, &ref_sol.moments.l1);
            let l2_err = mat3_max_rel_err(&rot_sol.moments.l2, &ref_sol.moments.l2);
            let sig_err = mat3_max_rel_err(&rot_sigma, &ref_sigma);
            let s_err = mat3_max_rel_err(&rot_seebeck, &ref_seebeck);
            let kap_err = mat3_max_rel_err(&rot_kappa, &ref_kappa);

            for (label, err) in [
                ("L_0", l0_err),
                ("L_1", l1_err),
                ("L_2", l2_err),
                ("sigma/tau", sig_err),
                ("S", s_err),
                ("kappa_e/tau", kap_err),
            ] {
                assert!(
                    err <= 1e-12,
                    "d={d} trial={trial}: {label} relative invariance error {err:.3e} > 1e-12"
                );
            }
        }

        assert!(
            max_naive_diag_drift > 0.1,
            "d={d}: expected O(1) gauge drift in naive diagonal sum, got {max_naive_diag_drift:.3e}"
        );
    }
}

#[test]
fn luttinger_warped_valence_manifold_invariance_and_cubic_isotropy() {
    // Analytic 3-band Luttinger-Kohn warped p-manifold (same symmetry class as
    // rocksalt MgO O 2p near Gamma):
    //   H_{ij}(k) = -A k^2 delta_{ij} - B k_i k_j - C k_i^2 delta_{ij}
    // Exact Hellmann-Feynman velocity matrices V_a = dH/dk_a:
    //   (V_a)_{ij} = -2 A k_a delta_{ij} - B (delta_{ia} k_j + k_i delta_{ja})
    //                - 2 C k_a delta_{ia} delta_{ij}
    // Along all 8 [111] cubic stars (k = q*(s0, s1, s2), s_i in {+-1}), the two
    // heavy-hole bands are EXACTLY 2-fold degenerate at E_hh(q) = -(3A + C) q^2,
    // and along the 6 [100] stars, the two transverse bands are EXACTLY 2-fold
    // degenerate at E_t(q) = -A q^2.
    let a_param = 0.65_f64;
    let b_param = 0.90_f64;
    let c_param = 0.45_f64;

    let velocity_3x3 = |k: [f64; 3]| -> [[[f64; 3]; 3]; 3] {
        let mut v = [[[0.0_f64; 3]; 3]; 3];
        for axis in 0..3 {
            for i in 0..3 {
                for j in 0..3 {
                    let mut val = 0.0;
                    if i == j {
                        val -= 2.0 * a_param * k[axis];
                        if i == axis {
                            val -= 2.0 * c_param * k[axis];
                        }
                    }
                    if i == axis {
                        val -= b_param * k[j];
                    }
                    if j == axis {
                        val -= b_param * k[i];
                    }
                    v[axis][i][j] = val;
                }
            }
        }
        v
    };

    let temp_k = 300.0;
    let kbt_ha = kelvin_to_hartree(temp_k);
    let mu_ha = -0.008; // p-type chemical potential inside the warped valence manifold
    let volume_bohr3 = 120.0;

    // Build a cubic-symmetric set of exact degenerate heavy-hole doublets along
    // two [111] shells (q = 0.05, 0.09) plus the 6 [100] doublets (q = 0.08).
    let mut base_clusters: Vec<SubspaceClusterTerm> = Vec::new();
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    let inv_s6 = 1.0 / 6.0_f64.sqrt();

    for &q in &[0.05_f64, 0.09_f64] {
        let e_hh = -(3.0 * a_param + c_param) * q * q;
        for &sx in &[-1.0_f64, 1.0] {
            for &sy in &[-1.0_f64, 1.0] {
                for &sz in &[-1.0_f64, 1.0] {
                    let k = [sx * q, sy * q, sz * q];
                    // Orthonormal basis spanning the 2D subspace orthogonal to (sx, sy, sz).
                    let basis = [
                        [sx * inv_s2, -sy * inv_s2, 0.0],
                        [sx * inv_s6, sy * inv_s6, -2.0 * sz * inv_s6],
                    ];
                    let v3 = velocity_3x3(k);
                    let v_sub = [
                        project_3x3_into_basis(&basis, &v3[0]),
                        project_3x3_into_basis(&basis, &v3[1]),
                        project_3x3_into_basis(&basis, &v3[2]),
                    ];
                    base_clusters.push(SubspaceClusterTerm {
                        energy_ha: e_hh,
                        k_weight: 1.0 / 22.0,
                        velocity_matrices: v_sub,
                    });
                }
            }
        }
    }
    let q100 = 0.08_f64;
    let e_100 = -a_param * q100 * q100;
    for axis in 0..3 {
        let other0 = (axis + 1) % 3;
        let other1 = (axis + 2) % 3;
        let mut b0 = [0.0; 3];
        let mut b1 = [0.0; 3];
        b0[other0] = 1.0;
        b1[other1] = 1.0;
        for &s in &[-1.0_f64, 1.0] {
            let mut k = [0.0; 3];
            k[axis] = s * q100;
            let v3 = velocity_3x3(k);
            let v_sub = [
                project_3x3_into_basis(&[b0, b1], &v3[0]),
                project_3x3_into_basis(&[b0, b1], &v3[1]),
                project_3x3_into_basis(&[b0, b1], &v3[2]),
            ];
            base_clusters.push(SubspaceClusterTerm {
                energy_ha: e_100,
                k_weight: 1.0 / 22.0,
                velocity_matrices: v_sub,
            });
        }
    }

    let ref_sol = solve_subspace_crta(&base_clusters, volume_bohr3, mu_ha, kbt_ha, 1e-12)
        .expect("luttinger solve")
        .expect("SPD");
    // Exact cubic isotropy: L_0, L_1, L_2 must be scalar multiples of I_3!
    for (name, m) in [
        ("L_0", &ref_sol.moments.l0),
        ("L_1", &ref_sol.moments.l1),
        ("L_2", &ref_sol.moments.l2),
    ] {
        let scale = m[0][0].abs().max(1e-30);
        assert!(
            (m[0][0] - m[1][1]).abs() / scale < 1e-14 && (m[0][0] - m[2][2]).abs() / scale < 1e-14,
            "Luttinger {name} diagonal must be isotropic: {m:?}"
        );
        for i in 0..3 {
            for j in 0..3 {
                if i != j {
                    assert!(
                        m[i][j].abs() / scale < 1e-14,
                        "Luttinger {name} off-diagonal must vanish: {m:?}"
                    );
                }
            }
        }
    }

    // Now rotate EVERY degenerate doublet by an independent random U_c in U(2):
    // 1. Subspace trace solver must stay invariant to <= 1e-12 and preserve exact cubic isotropy.
    // 2. Naive diagonal velocity sum breaks BOTH gauge invariance and cubic isotropy!
    let mut rng = SplitMix64(0x2026_1212_0073);
    let mut rot_clusters = Vec::with_capacity(base_clusters.len());
    let mut naive_base_l0 = [[0.0_f64; 3]; 3];
    let mut naive_rot_l0 = [[0.0_f64; 3]; 3];
    for c in &base_clusters {
        let u = random_unitary(2, &mut rng);
        let v_rot = [
            unitary_rotate(&u, &c.velocity_matrices[0]),
            unitary_rotate(&u, &c.velocity_matrices[1]),
            unitary_rotate(&u, &c.velocity_matrices[2]),
        ];
        let wt = (2.0 / volume_bohr3) * c.k_weight * minus_df_de_au(c.energy_ha - mu_ha, kbt_ha);
        let nb = naive_diag_velocity_tensor(&c.velocity_matrices);
        let nr = naive_diag_velocity_tensor(&v_rot);
        for i in 0..3 {
            for j in 0..3 {
                naive_base_l0[i][j] += wt * nb[i][j];
                naive_rot_l0[i][j] += wt * nr[i][j];
            }
        }
        rot_clusters.push(SubspaceClusterTerm {
            energy_ha: c.energy_ha,
            k_weight: c.k_weight,
            velocity_matrices: v_rot,
        });
    }

    let rot_sol = solve_subspace_crta(&rot_clusters, volume_bohr3, mu_ha, kbt_ha, 1e-12)
        .expect("rotated luttinger solve")
        .expect("SPD");
    let (ref_sig, ref_s, ref_k) = solution_to_si(&ref_sol, temp_k);
    let (rot_sig, rot_s, rot_k) = solution_to_si(&rot_sol, temp_k);
    let l0_err = mat3_max_rel_err(&rot_sol.moments.l0, &ref_sol.moments.l0);
    let l1_err = mat3_max_rel_err(&rot_sol.moments.l1, &ref_sol.moments.l1);
    let l2_err = mat3_max_rel_err(&rot_sol.moments.l2, &ref_sol.moments.l2);
    let sig_err = mat3_max_rel_err(&rot_sig, &ref_sig);
    let s_err = mat3_max_rel_err(&rot_s, &ref_s);
    let kap_err = mat3_max_rel_err(&rot_k, &ref_k);
    for (label, err) in [
        ("L_0", l0_err),
        ("L_1", l1_err),
        ("L_2", l2_err),
        ("sigma/tau", sig_err),
        ("S", s_err),
        ("kappa_e/tau", kap_err),
    ] {
        assert!(
            err <= 1e-12,
            "Luttinger warped p-manifold {label} invariance failed: {err:.3e}"
        );
    }

    // Confirm naive diagonal sum fails on this physical warped p-manifold:
    // it misses off-diagonal velocity weight (~2.4% vs <= 1e-12) AND drifts under U(2)!
    let naive_vs_true = mat3_max_rel_err(&naive_base_l0, &ref_sol.moments.l0);
    let naive_rot_drift = mat3_max_rel_err(&naive_rot_l0, &naive_base_l0);
    assert!(
        naive_vs_true > 1e-2,
        "naive diagonal sum should miss off-diagonal Luttinger velocity weight (got {naive_vs_true:.3e})"
    );
    assert!(
        naive_rot_drift > 1e-2,
        "naive diagonal sum should drift under U(2) eigenbasis rotation (got {naive_rot_drift:.3e})"
    );
}

#[test]
fn subspace_velocity_trace_diagonal_reduction_matches_single_band_sum() {
    let diag_velocities = [
        [0.45, -0.22, 0.81],
        [-0.31, 0.67, 0.14],
        [0.12, 0.53, -0.74],
        [-0.88, -0.19, 0.36],
    ];
    for d in 1..=diag_velocities.len() {
        let mut v_sub = [
            ComplexMatrix::zeros(d, d).unwrap(),
            ComplexMatrix::zeros(d, d).unwrap(),
            ComplexMatrix::zeros(d, d).unwrap(),
        ];
        for m in 0..d {
            for a in 0..3 {
                v_sub[a][(m, m)] = Complex64::new(diag_velocities[m][a], 0.0);
            }
        }
        let w = subspace_velocity_trace_tensor(&v_sub).expect("diagonal trace");
        for a in 0..3 {
            for b in 0..3 {
                let expected: f64 = (0..d)
                    .map(|m| diag_velocities[m][a] * diag_velocities[m][b])
                    .sum();
                assert!(
                    (w[a][b] - expected).abs() < 1e-15,
                    "d={d} W[{a}][{b}] = {} != {expected}",
                    w[a][b]
                );
            }
        }

        let delta = 0.0123;
        let weight = 0.42;
        let prefactor = 0.025;
        let pairs: Vec<([f64; 3], f64, f64)> = (0..d)
            .map(|m| (diag_velocities[m], delta, weight))
            .collect();
        let m_pairs = accumulate_moments_from_pairs(&pairs, prefactor).unwrap();
        let m_sub = accumulate_subspace_onsager(&[(w, delta, weight)], prefactor).unwrap();
        for a in 0..3 {
            for b in 0..3 {
                assert!((m_sub.l0[a][b] - m_pairs.l0[a][b]).abs() < 1e-15);
                assert!((m_sub.l1[a][b] - m_pairs.l1[a][b]).abs() < 1e-15);
                assert!((m_sub.l2[a][b] - m_pairs.l2[a][b]).abs() < 1e-15);
            }
        }
    }
}

#[test]
fn subspace_velocity_trace_fail_closed_rejections_and_psd_boundaries() {
    // 1. Reject off-diagonal Hermiticity violation.
    let mut bad_offdiag = [
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
    ];
    bad_offdiag[0][(0, 1)] = Complex64::new(0.5, 0.25);
    bad_offdiag[0][(1, 0)] = Complex64::new(0.5, 0.25);
    let err = subspace_velocity_trace_tensor(&bad_offdiag).unwrap_err();
    assert!(
        err.to_string().contains("Hermiticity"),
        "expected Hermiticity rejection, got: {err}"
    );

    // 2. Reject non-zero imaginary diagonal entry.
    let mut bad_diag = [
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
    ];
    bad_diag[1][(0, 0)] = Complex64::new(1.0, 1e-6);
    let err = subspace_velocity_trace_tensor(&bad_diag).unwrap_err();
    assert!(
        err.to_string().contains("Hermiticity"),
        "expected diagonal Hermiticity rejection, got: {err}"
    );

    // 3. Reject non-square, mismatched, empty, and non-finite inputs.
    let bad_shape = [
        ComplexMatrix::zeros(2, 3).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
    ];
    assert!(subspace_velocity_trace_tensor(&bad_shape).is_err());

    let mismatched = [
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(3, 3).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
    ];
    assert!(subspace_velocity_trace_tensor(&mismatched).is_err());

    let empty = [
        ComplexMatrix::zeros(0, 0).unwrap(),
        ComplexMatrix::zeros(0, 0).unwrap(),
        ComplexMatrix::zeros(0, 0).unwrap(),
    ];
    assert!(subspace_velocity_trace_tensor(&empty).is_err());

    let mut non_finite = [
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
    ];
    non_finite[2][(1, 1)] = Complex64::new(f64::NAN, 0.0);
    assert!(subspace_velocity_trace_tensor(&non_finite).is_err());

    // 4. Reject asymmetric W passed directly to accumulate_subspace_onsager.
    let asym_w = [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(accumulate_subspace_onsager(&[(asym_w, 0.0, 1.0)], 1.0).is_err());

    // 5. Accept PSD boundary cases cleanly: zero matrices and rank-1 Hermitian matrices.
    let zeros = [
        ComplexMatrix::zeros(3, 3).unwrap(),
        ComplexMatrix::zeros(3, 3).unwrap(),
        ComplexMatrix::zeros(3, 3).unwrap(),
    ];
    let diag_zero = subspace_velocity_trace_tensor_detailed(&zeros).expect("zero subspace");
    assert_eq!(diag_zero.tensor, [[0.0; 3]; 3]);
    assert_eq!(diag_zero.min_eigenvalue_au, 0.0);

    let mut rank1 = [
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
        ComplexMatrix::zeros(2, 2).unwrap(),
    ];
    rank1[0][(0, 1)] = Complex64::new(0.0, -1.0);
    rank1[0][(1, 0)] = Complex64::new(0.0, 1.0);
    let diag_rank1 = subspace_velocity_trace_tensor_detailed(&rank1).expect("rank-1 PSD boundary");
    assert!((diag_rank1.tensor[0][0] - 2.0).abs() < 1e-15);
    assert!(diag_rank1.tensor[1][1].abs() < 1e-15);
    assert!(diag_rank1.tensor[2][2].abs() < 1e-15);
    assert!(diag_rank1.min_eigenvalue_au.abs() < 1e-15);
    assert!((diag_rank1.max_eigenvalue_au - 2.0).abs() < 1e-15);
}

#[test]
fn t1_degenerate_states_default_guard_remains_strictly_active() {
    let kbt_ha = kelvin_to_hartree(300.0);
    let mu_ha = 0.0;
    let config = TransportPointConfig::default();
    let lattice = [
        [2.0 * PI, 0.0, 0.0],
        [0.0, 2.0 * PI, 0.0],
        [0.0, 0.0, 2.0 * PI],
    ];
    let volume = (2.0 * PI).powi(3);

    // 2x2x2 uniform mesh with a 3-fold degenerate manifold at Gamma (like MgO O 2p VBM)
    // plus a high conduction band satisfying thermal headroom.
    let mut k_data = Vec::new();
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let frac = [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0];
                let is_gamma = ix == 0 && iy == 0 && iz == 0;
                let evals = if is_gamma {
                    vec![0.0, 1e-7, 2e-7, 1.0]
                } else {
                    vec![-0.08, -0.04, -0.01, 1.0]
                };
                let vels = vec![
                    [0.3, 0.1, -0.2],
                    [-0.2, 0.4, 0.1],
                    [0.1, -0.3, 0.5],
                    [0.0, 0.0, 0.0],
                ];
                k_data.push(
                    from_band_data(frac, 0.125, evals, vels, config.degeneracy_tolerance_ha)
                        .unwrap(),
                );
            }
        }
    }

    let direct_status =
        evaluate_transport_point_au(&k_data, volume, mu_ha, kbt_ha, config).unwrap();
    assert!(
        matches!(direct_status, PointStatus::DegenerateStates(_)),
        "T1 direct default path must reject active degenerate manifold, got {direct_status:?}"
    );

    let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &k_data).unwrap();
    let interp_status = grid
        .evaluate_point_au(&k_data, volume, mu_ha, kbt_ha, 4, config)
        .unwrap();
    assert!(
        matches!(interp_status, PointStatus::DegenerateStates(_)),
        "T1 tricubic_hermite default path must reject active degenerate manifold, got {interp_status:?}"
    );
}

fn off_sample_cubic(t: f64, t0: f64, c: f64, eps: f64) -> (f64, f64) {
    let dt = t - t0;
    let val = c * dt * dt * (t + 1.0) - eps;
    let deriv = c * (2.0 * dt * (t + 1.0) + dt * dt);
    (val, deriv)
}

#[test]
fn bernstein_certificate_catches_off_midpoint_off_subgrid_active_crossing_and_headroom_dip() {
    // Cubic gap polynomial `p(t) = 0.2 * (t - 1/12)^2 * (t + 1) - 5e-5` on cell 0:
    // positive at both endpoints, at t = 0.5, AND at EVERY sub = 12 midpoint sample
    // `(m + 0.5)/12`, yet strictly negative at `t* = 1/12`!
    let t0 = 1.0 / 12.0;
    let c = 0.2;
    let eps = 5e-5;
    let (p0, dp0) = off_sample_cubic(0.0, t0, c, eps);
    let (p1, dp1) = off_sample_cubic(1.0, t0, c, eps);
    let (p_mid, _) = off_sample_cubic(0.5, t0, c, eps);
    let (p_star, _) = off_sample_cubic(t0, t0, c, eps);

    assert!(p0 > 1e-3 && p1 > 0.3 && p_mid > 0.05);
    assert!(p_star < -4e-5);

    let kbt_ha = kelvin_to_hartree(300.0);
    let mu_ha = 0.0;
    let config = TransportPointConfig::default();
    let lattice = [
        [2.0 * PI, 0.0, 0.0],
        [0.0, 2.0 * PI, 0.0],
        [0.0, 0.0, 2.0 * PI],
    ];
    let volume = (2.0 * PI).powi(3);
    let mut k_data = Vec::new();
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let frac = [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0];
                let (e1, vx1) = if ix == 0 {
                    (p0, 2.0 * dp0)
                } else {
                    (p1, 2.0 * dp1)
                };
                let evals = vec![0.0, e1, 1.0];
                // Match band 0's velocities so `e_1(t) - e_0(t) == p(t_x)` identically!
                let vels = vec![[0.2, 0.2, 0.2], [0.2 + vx1, 0.2, 0.2], [0.0, 0.0, 0.0]];
                k_data.push(
                    from_band_data(frac, 0.125, evals, vels, config.degeneracy_tolerance_ha)
                        .unwrap(),
                );
            }
        }
    }

    let grid = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &k_data).unwrap();
    for ix in 0..2 {
        for m in 0..12 {
            let fx = (ix as f64 + (m as f64 + 0.5) / 12.0) / 2.0;
            let (e0, _) = grid.eval_at_fractional([fx, 0.25, 0.25], 0).unwrap();
            let (e1, _) = grid.eval_at_fractional([fx, 0.25, 0.25], 1).unwrap();
            assert!(
                e1 - e0 > 2.5e-4,
                "discrete sub=12 node (ix={ix}, m={m}) unexpectedly caught crossing: gap={}",
                e1 - e0
            );
        }
    }
    let (e0_star, _) = grid.eval_at_fractional([t0 / 2.0, 0.25, 0.25], 0).unwrap();
    let (e1_star, _) = grid.eval_at_fractional([t0 / 2.0, 0.25, 0.25], 1).unwrap();
    assert!(e1_star - e0_star < -4e-5);

    let status = grid
        .evaluate_point_au(&k_data, volume, mu_ha, kbt_ha, 12, config)
        .unwrap();
    assert!(
        matches!(
            status,
            PointStatus::DegenerateStates(_) | PointStatus::UncertifiedBandCrossing(_)
        ),
        "Bernstein certificate MUST fail closed on off-midpoint/off-subgrid active crossing, got {status:?}"
    );

    let tight_budget = CrossingCertBudget {
        max_depth: 1,
        max_boxes: 2,
    };
    let tight_status = grid
        .evaluate_point_au_with_cert_budget(
            &k_data,
            volume,
            mu_ha,
            kbt_ha,
            12,
            config,
            tight_budget,
        )
        .unwrap();
    assert!(
        !matches!(tight_status, PointStatus::Ok(_)),
        "tight budget must fail closed, got {tight_status:?}"
    );

    // Same off-sample dip on the TOP band around required_top_ha = mu + 20 k_B T.
    let req_top = mu_ha + config.thermal_window_kt * kbt_ha;
    let mut k_top_dip = Vec::new();
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let frac = [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0];
                let (e_top, vx_top) = if ix == 0 {
                    (req_top + p0, 2.0 * dp0)
                } else {
                    (req_top + p1, 2.0 * dp1)
                };
                let evals = vec![0.0, e_top];
                let vels = vec![[0.2, 0.2, 0.2], [vx_top, 0.0, 0.0]];
                k_top_dip.push(
                    from_band_data(frac, 0.125, evals, vels, config.degeneracy_tolerance_ha)
                        .unwrap(),
                );
            }
        }
    }
    let grid_top = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &k_top_dip).unwrap();
    let top_status = grid_top
        .evaluate_point_au(&k_top_dip, volume, mu_ha, kbt_ha, 12, config)
        .unwrap();
    assert!(
        matches!(
            top_status,
            PointStatus::InsufficientBands(_) | PointStatus::UncertifiedTopBandHeadroom(_)
        ),
        "Bernstein top-band certificate MUST fail closed on off-sample headroom dip, got {top_status:?}"
    );

    // Thermally inactive deep interior crossing (> 1500 k_B T below mu) still certifies Ok!
    let deep_shift = -2.0;
    let mut k_deep = Vec::new();
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let frac = [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0];
                let (e1_deep, vx1_deep) = if ix == 0 {
                    (deep_shift + p0, 2.0 * dp0)
                } else {
                    (deep_shift + p1, 2.0 * dp1)
                };
                let evals = vec![
                    deep_shift,
                    e1_deep,
                    0.002 * (ix as f64 - 0.5) + 0.001 * (iy as f64 - 0.5),
                    1.0,
                ];
                let vels = vec![
                    [0.0, 0.0, 0.0],
                    [vx1_deep, 0.0, 0.0],
                    [0.4 + 0.1 * ix as f64, 0.3 + 0.1 * iy as f64, 0.5],
                    [0.0, 0.0, 0.0],
                ];
                k_deep.push(
                    from_band_data(frac, 0.125, evals, vels, config.degeneracy_tolerance_ha)
                        .unwrap(),
                );
            }
        }
    }
    let grid_deep = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &k_deep).unwrap();
    let deep_status = grid_deep
        .evaluate_point_au(&k_deep, volume, mu_ha, kbt_ha, 4, config)
        .unwrap();
    assert!(
        matches!(deep_status, PointStatus::Ok(_)),
        "thermally inactive deep crossing must remain certified Ok, got {deep_status:?}"
    );
}

#[test]
fn tricubic_hermite_from_uniform_mesh_rejects_unsorted_nodal_eigenvalues() {
    let lattice = [
        [2.0 * PI, 0.0, 0.0],
        [0.0, 2.0 * PI, 0.0],
        [0.0, 0.0, 2.0 * PI],
    ];
    let mut k_data = Vec::new();
    for ix in 0..2 {
        for iy in 0..2 {
            for iz in 0..2 {
                let frac = [ix as f64 / 2.0, iy as f64 / 2.0, iz as f64 / 2.0];
                let mut kd = from_band_data(
                    frac,
                    0.125,
                    vec![0.0, 0.1],
                    vec![[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]],
                    1e-5,
                )
                .unwrap();
                if ix == 0 && iy == 0 && iz == 0 {
                    kd.eigenvalues_ha = vec![0.2, 0.1];
                }
                k_data.push(kd);
            }
        }
    }
    let err = TricubicHermiteGrid::from_uniform_mesh([2, 2, 2], lattice, &k_data).unwrap_err();
    assert!(
        err.to_string().contains("ascending"),
        "expected ascending nodal eigenvalue error, got: {err}"
    );
}
