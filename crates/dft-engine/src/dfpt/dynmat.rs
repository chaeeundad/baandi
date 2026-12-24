//! Stage 3 dynamical matrix assembly, raw Hermiticity / raw ASR / `q/-q`
//! diagnostics, and pre-ASR vs. post-ASR phonon diagonalization (Issue #228).
//!
//! Assembles the complete `3N x 3N` complex C-type harmonic force-constant matrix:
//!
//! ```text
//! C_{kappa a, kappa' b}(q) = C_elec,resp(q) + C_loc,onsite + C_nl,onsite + C_ewald(q)
//! ```
//!
//! where `C_elec,resp(q)` is evaluated in the **raw Hellmann-Feynman form**:
//!
//! ```text
//! C_{elec,resp}[(k,a),(k',b)](q)
//!   = Omega * sum_G (dV_loc^{k,a}(q + G))^* * dn_{k',b}^q(G)
//!   + 4 * sum_{k_pt} w_k * sum_{n=1}^{N_occ} <dV_NL^{k,a}(q) c_{n,k} | dpsi_{k',b}^q(n,k')>
//! ```
//!
//! Because `C_raw(q)` is NOT algebraically symmetrized before recording diagnostics,
//! `raw_hermiticity_max_ha_bohr2`, `raw_asr_residual_ha_bohr2` (at Gamma), and
//! `q_minus_q_max_diff_ha_bohr2` serve as unforgiving live audits of DFPT convergence.

use super::{
    DfptSettings, K_MATCH_TOLERANCE,
    kmap::{GroundStateContext, build_kq_mapping, per_atom_species, prepare_ground_state},
    response::{ModeResponse, ResponseWorkspace, solve_mode_response},
    sternheimer::dot_complex,
    validate_dfpt_scope,
};
use crate::{
    ionic::resolve_atomic_masses_amu,
    model::{ScfError, ScfOptions, SpeciesPotential},
    phonon::{
        PhononModeSet, apply_asr_detailed, diagonalize_dynamical_matrix, is_gamma_modulo_reciprocal,
    },
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_numerics::{Fft3d, FftPlan3d, linalg::ComplexMatrix};
use dft_physics::{
    data::{Array3, Complex64},
    dfpt_terms::{local_onsite_force_constants, nonlocal_onsite_force_constants},
    ewald::ewald_dynamical_matrix,
};
use dft_units::dynamics::amu_to_me;

/// `q`-independent on-site second-order ionic force-constant tensors (`Ha / Bohr^2`)
/// in input atom order (`0..N_atom`).
#[derive(Clone, Debug)]
pub struct OnsiteForceConstants {
    /// `local_ha_bohr2[kappa][alpha][beta]` from second derivative of local pseudopotential.
    pub local_ha_bohr2: Vec<[[f64; 3]; 3]>,
    /// `nonlocal_ha_bohr2[kappa][alpha][beta]` from second derivative of KB nonlocal operator.
    pub nonlocal_ha_bohr2: Vec<[[f64; 3]; 3]>,
}

/// Compute the `q`-independent on-site local and nonlocal second-order force constants
/// in input atom order (`Ha / Bohr^2`) from a prepared [`GroundStateContext`].
pub fn compute_onsite_force_constants(
    gs: &GroundStateContext,
    potentials: &[SpeciesPotential<'_>],
) -> Result<OnsiteForceConstants, ScfError> {
    let n_atoms = gs.atoms.len();
    let volume = gs.cell.volume_bohr3();

    // 1. Ground-state density Fourier coefficients on `gs.density_basis`.
    let dims = gs.grid_dims;
    let mut fft = FftPlan3d::new(dims)
        .map_err(|e| ScfError::Numerical(format!("dfpt onsite FFT plan: {e}")))?;
    let density_c = Array3::from_shape_fn(dims, |idx| Complex64::new(gs.density[idx], 0.0));
    let mut density_full_g = Array3::zeros(dims);
    fft.to_reciprocal(&density_c, &mut density_full_g)
        .map_err(|e| ScfError::Numerical(format!("dfpt onsite density FFT: {e}")))?;
    let density_g = gs.density_grid.gather(&density_full_g)?;

    // 2. Local on-site second derivatives (one Species per input atom -> 1:1 input order).
    let species = per_atom_species(&gs.atom_positions_bohr, &gs.atom_species_index, potentials);
    let local_ha_bohr2 =
        local_onsite_force_constants(&gs.density_basis, volume, &species, &density_g)?;

    // 3. Nonlocal on-site second derivatives summed over all ground-state k-points
    // (`NonlocalOperator::atoms()` matches input atom order 1:1).
    let mut nonlocal_ha_bohr2 = vec![[[0.0; 3]; 3]; n_atoms];
    for k_blk in &gs.k_blocks {
        let occupations = vec![2.0 * k_blk.point.weight; gs.n_occ];
        let nl_k = nonlocal_onsite_force_constants(
            k_blk.hamiltonian.nonlocal(),
            &k_blk.basis,
            k_blk.occupied_projector.occupied(),
            &occupations,
        )?;
        for (kappa, block) in nl_k.into_iter().enumerate() {
            for a in 0..3 {
                for b in 0..3 {
                    nonlocal_ha_bohr2[kappa][a][b] += block[a][b];
                }
            }
        }
    }

    Ok(OnsiteForceConstants {
        local_ha_bohr2,
        nonlocal_ha_bohr2,
    })
}

/// Complex entrywise Hermiticity defect `max_{p,q} |M[p][q] - conj(M[q][p])|`.
pub fn complex_hermiticity_defect(mat: &[Vec<Complex64>]) -> f64 {
    let mut max_err = 0.0_f64;
    for (i, row_i) in mat.iter().enumerate() {
        for (j, row_j) in mat.iter().enumerate().skip(i) {
            let err = (row_i[j] - row_j[i].conj()).norm();
            max_err = max_err.max(err);
        }
    }
    max_err
}

/// Complex translational acoustic sum rule violation at Gamma:
/// `max_{kappa, alpha, beta} max(|sum_{kappa'} C[k,a; k',b]|, |sum_{kappa'} C[k',a; k,b]|)`.
pub fn complex_asr_residual(c_mat: &[Vec<Complex64>]) -> f64 {
    let dim = c_mat.len();
    if dim == 0 || !dim.is_multiple_of(3) {
        return f64::NAN;
    }
    let n_atoms = dim / 3;
    let mut max_res = 0.0_f64;
    for k in 0..n_atoms {
        for a in 0..3 {
            for b in 0..3 {
                let mut row_sum = Complex64::default();
                let mut col_sum = Complex64::default();
                for kp in 0..n_atoms {
                    row_sum += c_mat[3 * k + a][3 * kp + b];
                    col_sum += c_mat[3 * kp + a][3 * k + b];
                }
                max_res = max_res.max(row_sum.norm()).max(col_sum.norm());
            }
        }
    }
    max_res
}

/// Mass-weight a `3N x 3N` complex force-constant matrix `C(q)` (`Ha / Bohr^2`)
/// into the dynamical matrix `D(q)` (`a.u.^-2`) using atomic masses in `m_e`.
pub fn mass_weight_dynamical_matrix(
    c_mat: &[Vec<Complex64>],
    masses_me: &[f64],
) -> Result<ComplexMatrix, ScfError> {
    let n_atoms = masses_me.len();
    let dim = 3 * n_atoms;
    if c_mat.len() != dim || c_mat.iter().any(|row| row.len() != dim) {
        return Err(ScfError::InvalidInput(
            "dfpt dynmat: force-constant matrix shape mismatch",
        ));
    }
    let mut d_mat = ComplexMatrix::zeros(dim, dim)
        .map_err(|e| ScfError::Numerical(format!("dfpt dynmat alloc: {e}")))?;
    for k in 0..n_atoms {
        for kp in 0..n_atoms {
            let inv_sqrt_m = 1.0 / (masses_me[k] * masses_me[kp]).sqrt();
            for a in 0..3 {
                for b in 0..3 {
                    let val = c_mat[3 * k + a][3 * kp + b] * inv_sqrt_m;
                    if !val.re.is_finite() || !val.im.is_finite() {
                        return Err(ScfError::NonFinite);
                    }
                    d_mat[(3 * k + a, 3 * kp + b)] = val;
                }
            }
        }
    }
    Ok(d_mat)
}

/// Return the Hermitianized matrix `0.5 * (M + M^H)` and the raw Hermiticity defect of `M`.
fn hermitianize_with_raw_defect(mat: &ComplexMatrix) -> Result<(ComplexMatrix, f64), ScfError> {
    let n = mat.rows();
    let mut herm = ComplexMatrix::zeros(n, n)
        .map_err(|e| ScfError::Numerical(format!("dfpt hermitianize alloc: {e}")))?;
    let mut defect = 0.0_f64;
    for i in 0..n {
        let diag = mat[(i, i)];
        defect = defect.max((diag - diag.conj()).norm());
        herm[(i, i)] = Complex64::new(diag.re, 0.0);
        for j in (i + 1)..n {
            let a = mat[(i, j)];
            let b = mat[(j, i)];
            defect = defect.max((a - b.conj()).norm());
            let avg = 0.5 * (a + b.conj());
            herm[(i, j)] = avg;
            herm[(j, i)] = avg.conj();
        }
    }
    Ok((herm, defect))
}

/// Complete DFPT force-constant matrix, raw diagnostics, and spectra at one wavevector `q`.
#[derive(Clone, Debug)]
pub struct QPointDfptResult {
    /// Requested fractional wavevector `q`.
    pub q_fractional: [f64; 3],
    /// Canonical wrapped wavevector in `[-1/2, 1/2)^3`.
    pub q_wrapped: [f64; 3],
    /// True iff `q_fractional` is equivalent to Gamma modulo `Z^3`.
    pub is_gamma: bool,
    /// Number of ground-state k-points whose `k+q` block reused an SCF k-point.
    pub reused_kq_count: usize,
    /// Number of unique auxiliary `k+q` blocks solved via fixed-density NSCF.
    pub extra_kq_count: usize,
    /// Combined indirect insulating gap across `{k}` and `{k+q}` (Hartree).
    pub combined_indirect_gap_ha: f64,
    /// Self-consistent DFPT iteration count per perturbation mode `3*kappa + alpha`.
    pub mode_iterations: Vec<usize>,
    /// Worst DFPT self-consistent potential `L^2` residual across all `3N` modes.
    pub max_scf_residual_l2: f64,
    /// Worst certified Sternheimer projected residual across all `(mode, k, n)` (Hartree).
    pub max_sternheimer_residual_ha: f64,
    /// Worst certified occupied-gauge leakage `||P_v dpsi||_2` across all `(mode, k, n)`.
    pub max_occupied_leakage: f64,
    /// Electronic linear-response force constants `C_elec,resp(q)` (`3N x 3N`, `Ha / Bohr^2`).
    pub electronic_response_ha_bohr2: Vec<Vec<Complex64>>,
    /// Ewald ionic dynamical matrix `C_ewald(q)` (`3N x 3N`, `Ha / Bohr^2`).
    pub ewald_ha_bohr2: Vec<Vec<Complex64>>,
    /// Raw UNSYMMETRIZED total force-constant matrix `C_raw(q)` (`3N x 3N`, `Ha / Bohr^2`).
    pub raw_force_constants_ha_bohr2: Vec<Vec<Complex64>>,
    /// Raw entrywise Hermiticity defect `max |C_raw[p][q] - conj(C_raw[q][p])|` (`Ha / Bohr^2`).
    pub raw_hermiticity_max_ha_bohr2: f64,
    /// Raw translational ASR residual at Gamma (`Ha / Bohr^2`), recorded BEFORE any ASR;
    /// `None` at non-Gamma `q`.
    pub raw_asr_residual_ha_bohr2: Option<f64>,
    /// Maximum imaginary component `max |Im C_raw|` at Gamma (`Ha / Bohr^2`); `None` at non-Gamma `q`.
    pub raw_gamma_imag_max_ha_bohr2: Option<f64>,
    /// Translational ASR residual AFTER projection at Gamma (`Ha / Bohr^2`); `None` at non-Gamma `q`.
    pub asr_residual_after_ha_bohr2: Option<f64>,
    /// Number of ASR iterations applied at Gamma (`0` at non-Gamma `q`).
    pub asr_iterations: usize,
    /// Whether the requested ASR projection converged (`true` at non-Gamma `q`).
    pub asr_converged: bool,
    /// `max |C_raw(-q) - conj(C_raw(q))|` (`Ha / Bohr^2`) when `-q (mod Z^3)` is also
    /// present in `settings.q_points`; `None` otherwise.
    pub q_minus_q_max_diff_ha_bohr2: Option<f64>,
    /// `max |D_raw(-q) - conj(D_raw(q))|` (`a.u.^-2`) when `-q (mod Z^3)` is present.
    pub q_minus_q_dynmat_max_diff_au2: Option<f64>,
    /// Raw UNSYMMETRIZED mass-weighted dynamical matrix `D_raw(q)` (`a.u.^-2`).
    pub raw_dynamical_matrix_au2: ComplexMatrix,
    /// Pre-ASR phonon spectrum (preserving negative eigenvalues / imaginary modes verbatim;
    /// `hermiticity_defect` records the raw defect of `D_raw` before Hermitianization).
    pub raw: PhononModeSet,
    /// Post-ASR phonon spectrum at Gamma (reusing `phonon::apply_asr_detailed`); at non-Gamma `q`,
    /// single-q ASR does not apply and `asr` equals `raw`.
    pub asr: PhononModeSet,
}

/// Complete output of a native DFPT phonon calculation across all requested `q_points`.
#[derive(Clone, Debug)]
pub struct DfptPhononResult {
    pub settings: DfptSettings,
    pub prim_masses_amu: Vec<f64>,
    pub prim_masses_me: Vec<f64>,
    pub scf_energy_ha: f64,
    pub scf_iterations: usize,
    pub indirect_gap_ha: f64,
    pub grid_dims: [usize; 3],
    pub onsite_local_ha_bohr2: Vec<[[f64; 3]; 3]>,
    pub onsite_nonlocal_ha_bohr2: Vec<[[f64; 3]; 3]>,
    /// Worst `max |C_raw(-q) - conj(C_raw(q))|` (`Ha / Bohr^2`) across all `(q, -q)` pairs.
    pub q_minus_q_max_diff_ha_bohr2: Option<f64>,
    /// Worst `max |D_raw(-q) - conj(D_raw(q))|` (`a.u.^-2`) across all `(q, -q)` pairs.
    pub q_minus_q_dynmat_max_diff_au2: Option<f64>,
    pub q_results: Vec<QPointDfptResult>,
}

/// Solve all `3N` perturbations at a single wavevector `q` and assemble the full
/// force-constant matrix, diagnostics, and `raw` / `asr` phonon mode sets.
/// Also returns the individual [`ModeResponse`] records for inspection or testing.
#[allow(clippy::too_many_arguments)]
pub fn solve_q_point(
    gs: &GroundStateContext,
    onsite: &OnsiteForceConstants,
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    settings: &DfptSettings,
    prim_masses_me: &[f64],
    q_fractional: [f64; 3],
) -> Result<(QPointDfptResult, Vec<ModeResponse>), ScfError> {
    let n_atoms = gs.atoms.len();
    let dim = 3 * n_atoms;
    let volume = gs.cell.volume_bohr3();

    let kq_map = build_kq_mapping(
        gs,
        potentials,
        options,
        q_fractional,
        settings.ground_state_eigen_tolerance_ha,
        settings.min_insulating_gap_ha,
    )?;
    let mut workspace = ResponseWorkspace::new(gs, &kq_map, options.functional)?;

    let mut responses = Vec::with_capacity(dim);
    let mut mode_iterations = Vec::with_capacity(dim);
    let mut max_scf_residual_l2 = 0.0_f64;
    let mut max_sternheimer_residual_ha = 0.0_f64;
    let mut max_occupied_leakage = 0.0_f64;

    for kappa in 0..n_atoms {
        for alpha in 0..3 {
            let resp = solve_mode_response(
                gs,
                &kq_map,
                &mut workspace,
                potentials,
                options,
                settings,
                kappa,
                alpha,
            )?;
            mode_iterations.push(resp.iterations);
            max_scf_residual_l2 = max_scf_residual_l2.max(resp.potential_residual_l2);
            max_sternheimer_residual_ha =
                max_sternheimer_residual_ha.max(resp.max_sternheimer_residual_ha);
            max_occupied_leakage = max_occupied_leakage.max(resp.max_occupied_leakage);
            responses.push(resp);
        }
    }

    // 1. Electronic linear-response force constants (raw Hellmann-Feynman form):
    // C_elec,resp[(k,a),(k',b)](q)
    //   = Omega * sum_G (dV_loc^{k,a}(q+G))^* * dn_{k',b}^q(G)
    //   + 4 * sum_k w_k sum_n <dV_NL^{k,a}(q) c_{nk} | dpsi_{k',b}^q(n,k')>
    let mut electronic_response_ha_bohr2 = vec![vec![Complex64::default(); dim]; dim];
    for p in 0..dim {
        let resp_p = &responses[p];
        for q_idx in 0..dim {
            let resp_q = &responses[q_idx];

            // Local response term: Omega * sum_G (dV_loc^p(G))^* * dn^q(G).
            let mut loc_sum = Complex64::default();
            for (&dv_g, &dn_g) in resp_p.dv_loc_g.iter().zip(&resp_q.dn_g) {
                loc_sum += dv_g.conj() * dn_g;
            }
            let c_loc = loc_sum * volume;

            // Nonlocal response term: 4 * sum_k w_k sum_n <dV_NL^p c_{nk} | dpsi^q_{nk'}>.
            let mut nl_sum = Complex64::default();
            for (ik, k_blk) in gs.k_blocks.iter().enumerate() {
                let w_k = k_blk.point.weight;
                let mut k_acc = Complex64::default();
                for n in 0..gs.n_occ {
                    k_acc += dot_complex(&resp_p.dv_nl_psi[ik][n], &resp_q.dpsi[ik][n]);
                }
                nl_sum += k_acc * (4.0 * w_k);
            }

            let val = c_loc + nl_sum;
            if !val.re.is_finite() || !val.im.is_finite() {
                return Err(ScfError::NonFinite);
            }
            electronic_response_ha_bohr2[p][q_idx] = val;
        }
    }

    // 2. Ewald dynamical matrix C_ewald(q) using exact unwrapped `gs.atoms`
    // (1:1 phase alignment with `gs.atom_positions_bohr`, `dV_loc(q)`, and `dV_NL(q)`).
    let charges: Vec<f64> = gs
        .atom_species_index
        .iter()
        .map(|&sp| potentials[sp].potential.z_valence())
        .collect();
    let ewald_ha_bohr2 =
        ewald_dynamical_matrix(&gs.cell, &gs.atoms, &charges, workspace.q_wrapped)?;

    // 3. Raw total force-constant matrix C_raw(q) (UNSYMMETRIZED).
    let mut raw_force_constants_ha_bohr2 = vec![vec![Complex64::default(); dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            raw_force_constants_ha_bohr2[i][j] =
                electronic_response_ha_bohr2[i][j] + ewald_ha_bohr2[i][j];
        }
    }
    for kappa in 0..n_atoms {
        for a in 0..3 {
            for b in 0..3 {
                let onsite_val =
                    onsite.local_ha_bohr2[kappa][a][b] + onsite.nonlocal_ha_bohr2[kappa][a][b];
                raw_force_constants_ha_bohr2[3 * kappa + a][3 * kappa + b] +=
                    Complex64::new(onsite_val, 0.0);
            }
        }
    }

    let raw_hermiticity_max_ha_bohr2 = complex_hermiticity_defect(&raw_force_constants_ha_bohr2);
    let raw_dynamical_matrix_au2 =
        mass_weight_dynamical_matrix(&raw_force_constants_ha_bohr2, prim_masses_me)?;
    let (d_herm, raw_dynmat_defect) = hermitianize_with_raw_defect(&raw_dynamical_matrix_au2)?;
    let mut raw_modes = diagonalize_dynamical_matrix(&d_herm)?;
    // Preserve the TRUE pre-Hermitianization defect of D_raw (never hide discrepancy!).
    raw_modes.hermiticity_defect = raw_dynmat_defect;

    let is_gamma = is_gamma_modulo_reciprocal(q_fractional);
    let (
        raw_asr_residual_ha_bohr2,
        raw_gamma_imag_max_ha_bohr2,
        asr_residual_after_ha_bohr2,
        asr_iterations,
        asr_converged,
        asr_modes,
    ) = if is_gamma {
        let raw_asr = complex_asr_residual(&raw_force_constants_ha_bohr2);
        let raw_imag = raw_force_constants_ha_bohr2
            .iter()
            .flatten()
            .map(|z| z.im.abs())
            .fold(0.0_f64, f64::max);
        let phi_real: Vec<Vec<f64>> = raw_force_constants_ha_bohr2
            .iter()
            .map(|row| row.iter().map(|z| z.re).collect())
            .collect();
        let asr_app = apply_asr_detailed(&phi_real, settings.asr, true)?;
        let asr_complex: Vec<Vec<Complex64>> = asr_app
            .force_constants_ha_bohr2
            .iter()
            .map(|row| row.iter().map(|&v| Complex64::new(v, 0.0)).collect())
            .collect();
        let d_asr = mass_weight_dynamical_matrix(&asr_complex, prim_masses_me)?;
        let asr_modes = diagonalize_dynamical_matrix(&d_asr)?;
        (
            Some(raw_asr),
            Some(raw_imag),
            Some(asr_app.residual_after_ha_bohr2),
            asr_app.iterations,
            asr_app.converged,
            asr_modes,
        )
    } else {
        (None, None, None, 0, true, raw_modes.clone())
    };

    let q_result = QPointDfptResult {
        q_fractional,
        q_wrapped: workspace.q_wrapped,
        is_gamma,
        reused_kq_count: kq_map.reused_count(),
        extra_kq_count: kq_map.extra_blocks.len(),
        combined_indirect_gap_ha: kq_map.combined_indirect_gap_ha,
        mode_iterations,
        max_scf_residual_l2,
        max_sternheimer_residual_ha,
        max_occupied_leakage,
        electronic_response_ha_bohr2,
        ewald_ha_bohr2,
        raw_force_constants_ha_bohr2,
        raw_hermiticity_max_ha_bohr2,
        raw_asr_residual_ha_bohr2,
        raw_gamma_imag_max_ha_bohr2,
        asr_residual_after_ha_bohr2,
        asr_iterations,
        asr_converged,
        q_minus_q_max_diff_ha_bohr2: None,
        q_minus_q_dynmat_max_diff_au2: None,
        raw_dynamical_matrix_au2,
        raw: raw_modes,
        asr: asr_modes,
    };

    Ok((q_result, responses))
}

fn is_neg_q_mod_z(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|axis| {
        let s = a[axis] + b[axis];
        (s - s.round()).abs() <= K_MATCH_TOLERANCE
    })
}

/// Run a complete native DFPT phonon calculation for all wavevectors in `settings.q_points`.
pub fn run_dfpt_phonons(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    k_points: &[KPoint],
    settings: &DfptSettings,
) -> Result<DfptPhononResult, ScfError> {
    settings.validate()?;
    validate_dfpt_scope(
        cell,
        atoms,
        potentials,
        options,
        k_points,
        &settings.q_points,
    )?;

    let prim_masses_amu =
        resolve_atomic_masses_amu(atoms, potentials, &settings.mass_overrides_amu)?;
    let prim_masses_me: Vec<f64> = prim_masses_amu.iter().map(|&m| amu_to_me(m)).collect();

    let gs = prepare_ground_state(cell, atoms, potentials, options, k_points, settings)?;
    let onsite = compute_onsite_force_constants(&gs, potentials)?;

    let mut q_results = Vec::with_capacity(settings.q_points.len());
    for &q_frac in &settings.q_points {
        let (q_res, _) = solve_q_point(
            &gs,
            &onsite,
            potentials,
            options,
            settings,
            &prim_masses_me,
            q_frac,
        )?;
        q_results.push(q_res);
    }

    // Populate q / -q conjugation consistency diagnostics across all paired q-points.
    let mut global_c_diff: Option<f64> = None;
    let mut global_d_diff: Option<f64> = None;
    let n_q = q_results.len();
    let mut pair_c_diffs: Vec<Option<f64>> = vec![None; n_q];
    let mut pair_d_diffs: Vec<Option<f64>> = vec![None; n_q];

    for i in 0..n_q {
        for j in 0..n_q {
            if is_neg_q_mod_z(q_results[i].q_wrapped, q_results[j].q_wrapped) {
                let c_a = &q_results[i].raw_force_constants_ha_bohr2;
                let c_b = &q_results[j].raw_force_constants_ha_bohr2;
                let dim = c_a.len();
                let mut max_c = 0.0_f64;
                let mut max_d = 0.0_f64;
                for r in 0..dim {
                    for c in 0..dim {
                        max_c = max_c.max((c_b[r][c] - c_a[r][c].conj()).norm());
                        let da = q_results[i].raw_dynamical_matrix_au2[(r, c)];
                        let db = q_results[j].raw_dynamical_matrix_au2[(r, c)];
                        max_d = max_d.max((db - da.conj()).norm());
                    }
                }
                pair_c_diffs[i] = Some(pair_c_diffs[i].map_or(max_c, |v| v.max(max_c)));
                pair_d_diffs[i] = Some(pair_d_diffs[i].map_or(max_d, |v| v.max(max_d)));
                global_c_diff = Some(global_c_diff.map_or(max_c, |v| v.max(max_c)));
                global_d_diff = Some(global_d_diff.map_or(max_d, |v| v.max(max_d)));
            }
        }
    }
    for (i, q_res) in q_results.iter_mut().enumerate() {
        q_res.q_minus_q_max_diff_ha_bohr2 = pair_c_diffs[i];
        q_res.q_minus_q_dynmat_max_diff_au2 = pair_d_diffs[i];
    }

    Ok(DfptPhononResult {
        settings: settings.clone(),
        prim_masses_amu,
        prim_masses_me,
        scf_energy_ha: gs.scf_energy_ha,
        scf_iterations: gs.scf_iterations,
        indirect_gap_ha: gs.indirect_gap_ha,
        grid_dims: gs.grid_dims,
        onsite_local_ha_bohr2: onsite.local_ha_bohr2,
        onsite_nonlocal_ha_bohr2: onsite.nonlocal_ha_bohr2,
        q_minus_q_max_diff_ha_bohr2: global_c_diff,
        q_minus_q_dynmat_max_diff_au2: global_d_diff,
        q_results,
    })
}
