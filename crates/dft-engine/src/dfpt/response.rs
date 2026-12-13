//! Self-consistent DFPT linear-response loop (Stage 2 of Issue #228).
//!
//! For each atomic perturbation `(kappa, alpha)` at wavevector `q`, solves the
//! coupled Sternheimer + Hartree + LDA XC linear-response fixed-point problem:
//!
//! 1. Bare perturbation:
//!    - Local `dV_loc^{kappa, alpha}(q + G)` on the `q`-shifted density sphere.
//!    - Nonlocal `dV_NL^{kappa, alpha}(q) |c_{n,k}>` in `B(k')` (`k + q = k' + G_0`).
//! 2. Projected Sternheimer solve for all `(k in K_full, n in 0..N_occ)` with
//!    total perturbation `dV_SCF^q = dV_loc^q + dV_NL^q + dV_Hxc^q`.
//! 3. Complex periodic induced density on inversion-symmetric full k-mesh:
//!    `dn^q(r) = (4 / Omega) sum_k w_k sum_n exp(-i G_0.r) u_{n,k,fft}^*(r) du_{n,k',fft}(r)`
//!    (NEVER taking `Re[...]` at `q != 0`!).
//! 4. Induced Hartree (`4 pi dn^q(G) / |q + G|^2`, zero for `|q + G|^2 <= 1e-24`)
//!    + analytic LDA XC (`f_xc(n_0(r)) * dn^q(r)`).
//! 5. Complex Type-II Anderson / Pulay acceleration on `dV_Hxc^q(r)` to tight
//!    self-consistent tolerance (`<= settings.scf_tolerance`).

use super::{
    DfptSettings,
    kmap::{GroundStateContext, KqMapping},
    sternheimer::{
        KineticPreconditioner, ShiftedSternheimerOp, SternheimerOptions, dot_real,
        recommended_shift_alpha, solve_sternheimer_cg,
    },
};
use crate::{
    Functional,
    model::{ScfError, ScfOptions, SpeciesPotential},
};
use dft_numerics::{Fft3d, FftPlan3d, RealMatrix, symmetric_eigh};
use dft_physics::{
    data::{Array3, Complex64, Hartree},
    dfpt_terms::{
        ZERO_MOMENTUM_SQ, apply_nonlocal_derivative, local_potential_derivative_fft_grid,
    },
    xc::{XcFunctional, lda_fxc_on_grid},
};
use std::f64::consts::{PI, TAU};

/// Type-II Anderson / Pulay mixer over a complex field treated as `R^{2 N_fft}`.
struct ComplexAndersonMixer {
    beta: f64,
    max_history: usize,
    prev_x: Option<Vec<Complex64>>,
    prev_f: Option<Vec<Complex64>>,
    dx: Vec<Vec<Complex64>>,
    df: Vec<Vec<Complex64>>,
}

impl ComplexAndersonMixer {
    fn new(beta: f64, max_history: usize) -> Self {
        Self {
            beta,
            max_history,
            prev_x: None,
            prev_f: None,
            dx: Vec::with_capacity(max_history),
            df: Vec::with_capacity(max_history),
        }
    }

    /// Compute the next input iterate `x_next` from current `(x_in, x_out)`.
    fn mix(&mut self, x_in: &[Complex64], x_out: &[Complex64]) -> Result<Vec<Complex64>, ScfError> {
        let len = x_in.len();
        debug_assert_eq!(len, x_out.len());
        let f_cur: Vec<Complex64> = x_out.iter().zip(x_in).map(|(y, x)| *y - *x).collect();

        if let (Some(px), Some(pf)) = (self.prev_x.as_ref(), self.prev_f.as_ref()) {
            let dx_new: Vec<Complex64> = x_in.iter().zip(px).map(|(a, b)| *a - *b).collect();
            let df_new: Vec<Complex64> = f_cur.iter().zip(pf).map(|(a, b)| *a - *b).collect();
            if self.dx.len() == self.max_history {
                self.dx.remove(0);
                self.df.remove(0);
            }
            self.dx.push(dx_new);
            self.df.push(df_new);
        }

        let m = self.df.len();
        let mut x_next: Vec<Complex64> = x_in
            .iter()
            .zip(&f_cur)
            .map(|(x, f)| *x + self.beta * *f)
            .collect();

        if m > 0 {
            // Column-normalize each secant pair by `s_i = ||df_i||_2` so the Gram matrix
            // has unit diagonal `G_{ii} = 1` across all residual scales (1e-1 down to 1e-14),
            // preventing old O(1) history entries from masking new tiny-residual secants.
            let mut active: Vec<(usize, f64)> = Vec::with_capacity(m);
            for (i, dfi) in self.df.iter().enumerate() {
                let s = dot_real(dfi, dfi).sqrt();
                if s.is_finite() && s > 1.0e-30 {
                    active.push((i, 1.0 / s));
                }
            }
            let p = active.len();
            if p > 0 {
                let mut gram = RealMatrix::zeros(p, p)
                    .map_err(|e| ScfError::Numerical(format!("dfpt mixer Gram alloc: {e}")))?;
                let mut rhs = vec![0.0_f64; p];
                for (ai, &(idx_i, inv_si)) in active.iter().enumerate() {
                    rhs[ai] = dot_real(&self.df[idx_i], &f_cur) * inv_si;
                    gram[(ai, ai)] = 1.0;
                    for (aj, &(idx_j, inv_sj)) in active.iter().enumerate().skip(ai + 1) {
                        let g_ij = dot_real(&self.df[idx_i], &self.df[idx_j]) * inv_si * inv_sj;
                        gram[(ai, aj)] = g_ij;
                        gram[(aj, ai)] = g_ij;
                    }
                }
                let (evals, evecs) = symmetric_eigh(&gram)
                    .map_err(|e| ScfError::Numerical(format!("dfpt mixer Gram EVD: {e}")))?;
                let lam_max = evals.iter().copied().fold(0.0_f64, f64::max);
                let cut = 1.0e-12 * lam_max;
                let mut gamma_scaled = vec![0.0_f64; p];
                if lam_max > 0.0 {
                    for (k, &lam) in evals.iter().enumerate() {
                        if lam > cut {
                            let mut proj = 0.0_f64;
                            for (ai, &r) in rhs.iter().enumerate() {
                                proj += evecs[(ai, k)] * r;
                            }
                            let weight = proj / lam;
                            for (ai, g_slot) in gamma_scaled.iter_mut().enumerate() {
                                *g_slot += weight * evecs[(ai, k)];
                            }
                        }
                    }
                }
                for (ai, &(idx_i, inv_si)) in active.iter().enumerate() {
                    let g = gamma_scaled[ai] * inv_si;
                    if g == 0.0 || !g.is_finite() {
                        continue;
                    }
                    for ((dst, &dxi), &dfi) in
                        x_next.iter_mut().zip(&self.dx[idx_i]).zip(&self.df[idx_i])
                    {
                        *dst -= g * (dxi + self.beta * dfi);
                    }
                }
            }
        }

        self.prev_x = Some(x_in.to_vec());
        self.prev_f = Some(f_cur);
        Ok(x_next)
    }
}

/// Reusable precomputed workspace for all `3 * N_atom` perturbations at a single `q`.
pub struct ResponseWorkspace {
    pub q_wrapped: [f64; 3],
    pub q_cart: [f64; 3],
    /// Analytic LDA XC kernel `f_xc(n_0(r))` in `Ha * Bohr^3` on `grid_dims` (C-order flat).
    pub f_xc_grid: Vec<f64>,
    /// Coulomb kernel `4 pi / |q + G|^2` on canonical FFT grid `grid_dims` (`0` if `|q + G|^2 <= 1e-24`).
    pub hartree_kernel_q: Array3<f64>,
    /// Precomputed real-space periodic ground-state orbitals `u_fft[ik][n] = to_real(scatter(c_{n,k}))`
    /// (`= sqrt(Omega) * u_{n,k}(r)`).
    pub u_fft: Vec<Vec<Array3<Complex64>>>,
    /// Precomputed Umklapp phase `exp(+i G_0 . r)` for each ground-state `ik` (`None` when `G_0 == [0,0,0]`).
    pub umklapp_pos: Vec<Option<Array3<Complex64>>>,
    fft: FftPlan3d,
}

impl ResponseWorkspace {
    /// Prepare reusable FFT plan, XC kernel, q-shifted Coulomb kernel, real-space
    /// ground-state orbitals, and Umklapp phase tables for wavevector `q`.
    pub fn new(
        gs: &GroundStateContext,
        kq_map: &KqMapping,
        functional: Functional,
    ) -> Result<Self, ScfError> {
        let q_wrapped = dft_geometry::kpoints::wrap_fractional(kq_map.q_fractional)
            .map_err(|_| ScfError::InvalidInput("dfpt response: invalid fractional q"))?;
        let b = gs.cell.reciprocal_columns_inverse_bohr();
        let q_cart: [f64; 3] = std::array::from_fn(|a| {
            b[a][0] * q_wrapped[0] + b[a][1] * q_wrapped[1] + b[a][2] * q_wrapped[2]
        });

        let xc_func = match functional {
            Functional::LdaPz => XcFunctional::LdaPz,
            Functional::LdaPw => XcFunctional::LdaPw,
            Functional::Pbe => {
                return Err(ScfError::InvalidInput(
                    "dfpt response: PBE is unsupported in Phase 1 LDA DFPT",
                ));
            }
        };
        let density_slice = gs.density.as_slice().ok_or(ScfError::InvalidInput(
            "dfpt response: ground-state density must be contiguous",
        ))?;
        let f_xc_grid = lda_fxc_on_grid(xc_func, density_slice)?;

        let dims = gs.grid_dims;
        let signed = |idx: usize, n: usize| -> f64 {
            if idx <= (n - 1) / 2 {
                idx as f64
            } else {
                idx as f64 - n as f64
            }
        };
        let mut hartree_kernel_q = Array3::zeros(dims);
        for ((i, j, k), slot) in hartree_kernel_q.indexed_iter_mut() {
            let m = [signed(i, dims[0]), signed(j, dims[1]), signed(k, dims[2])];
            let qpg = [
                q_cart[0] + b[0][0] * m[0] + b[0][1] * m[1] + b[0][2] * m[2],
                q_cart[1] + b[1][0] * m[0] + b[1][1] * m[1] + b[1][2] * m[2],
                q_cart[2] + b[2][0] * m[0] + b[2][1] * m[1] + b[2][2] * m[2],
            ];
            let norm2 = qpg[0] * qpg[0] + qpg[1] * qpg[1] + qpg[2] * qpg[2];
            if !norm2.is_finite() {
                return Err(ScfError::NonFinite);
            }
            *slot = if norm2 <= ZERO_MOMENTUM_SQ {
                0.0
            } else {
                4.0 * PI / norm2
            };
        }

        let mut fft = FftPlan3d::new(dims)
            .map_err(|e| ScfError::Numerical(format!("dfpt response FFT plan: {e}")))?;

        let mut u_fft = Vec::with_capacity(gs.k_blocks.len());
        for k_blk in &gs.k_blocks {
            let mut bands_r = Vec::with_capacity(gs.n_occ);
            for n in 0..gs.n_occ {
                let scattered = k_blk.grid.scatter(k_blk.occupied_column(n))?;
                let mut real = Array3::zeros(dims);
                fft.to_real(&scattered, &mut real)
                    .map_err(|e| ScfError::Numerical(format!("dfpt response u_nk FFT: {e}")))?;
                bands_r.push(real);
            }
            u_fft.push(bands_r);
        }

        let mut umklapp_pos = Vec::with_capacity(kq_map.entries.len());
        for entry in &kq_map.entries {
            let g0 = entry.g0_miller;
            if g0 == [0, 0, 0] {
                umklapp_pos.push(None);
            } else {
                let phase = Array3::from_shape_fn(dims, |(i, j, k)| {
                    let angle = TAU
                        * (f64::from(g0[0]) * (i as f64) / (dims[0] as f64)
                            + f64::from(g0[1]) * (j as f64) / (dims[1] as f64)
                            + f64::from(g0[2]) * (k as f64) / (dims[2] as f64));
                    Complex64::from_polar(1.0, angle)
                });
                umklapp_pos.push(Some(phase));
            }
        }

        Ok(Self {
            q_wrapped,
            q_cart,
            f_xc_grid,
            hartree_kernel_q,
            u_fft,
            umklapp_pos,
            fft,
        })
    }

    /// Evaluate complex induced Hartree + LDA XC potential `dV_Hxc(r)` from `dn_r(r)`.
    /// Also returns `dn_g` (forward `1/N` FFT coefficients of `dn_r`).
    pub fn evaluate_induced_hxc(
        &mut self,
        dn_r: &Array3<Complex64>,
    ) -> Result<(Array3<Complex64>, Array3<Complex64>), ScfError> {
        let dims = self.hartree_kernel_q.raw_dim();
        let mut dn_g = Array3::zeros(dims);
        self.fft
            .to_reciprocal(dn_r, &mut dn_g)
            .map_err(|e| ScfError::Numerical(format!("dfpt dn_r->dn_g FFT: {e}")))?;

        let mut dv_h_g = Array3::zeros(dims);
        for ((dst, &ng), &kern) in dv_h_g.iter_mut().zip(&dn_g).zip(&self.hartree_kernel_q) {
            *dst = ng * kern;
        }
        let mut dv_hxc_r = Array3::zeros(dims);
        self.fft
            .to_real(&dv_h_g, &mut dv_hxc_r)
            .map_err(|e| ScfError::Numerical(format!("dfpt dV_H FFT: {e}")))?;

        for ((v, &dn), &fxc) in dv_hxc_r.iter_mut().zip(dn_r).zip(&self.f_xc_grid) {
            *v += dn * fxc;
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err(ScfError::NonFinite);
            }
        }
        Ok((dn_g, dv_hxc_r))
    }
}

/// Converged self-consistent linear response for one atomic perturbation `(kappa, alpha)` at `q`.
#[derive(Clone, Debug)]
pub struct ModeResponse {
    pub kappa: usize,
    pub alpha: usize,
    pub q_wrapped: [f64; 3],
    /// Self-consistent complex periodic induced density `Delta^q n(r)` in `e / Bohr^4`.
    pub dn_r: Array3<Complex64>,
    /// Forward `1/N` FFT coefficients `Delta^q n(G)` of `dn_r`.
    pub dn_g: Array3<Complex64>,
    /// Bare first-order local ionic potential `dV_loc^{kappa, alpha}(q + G)` on canonical FFT grid.
    pub dv_loc_g: Array3<Complex64>,
    /// Self-consistent induced screening potential `Delta^q V_Hxc(r)` in `Ha / Bohr`.
    pub dv_hxc_r: Array3<Complex64>,
    /// Total self-consistent local first-order potential `dV_loc(r) + dV_Hxc(r)` in `Ha / Bohr`.
    pub dv_scf_r: Array3<Complex64>,
    /// Bare nonlocal perturbation vectors `dV_NL^{kappa, alpha}(q) |c_{n,k}>` in `B(k')`,
    /// indexed `[ik][n][ig_kq]`.
    pub dv_nl_psi: Vec<Vec<Vec<Complex64>>>,
    /// Converged first-order wavefunctions `|Delta^q c_{n,k'}>` in `B(k')`,
    /// indexed `[ik][n][ig_kq]`, satisfying `P_v^{(k')} |dpsi> = 0`.
    pub dpsi: Vec<Vec<Vec<Complex64>>>,
    pub iterations: usize,
    pub converged: bool,
    /// Final `L^2` potential residual `((Omega / N) sum_r |dV_Hxc_out - dV_Hxc_in|^2)^{1/2}`.
    pub potential_residual_l2: f64,
    /// Final `L^2` density change `((Omega / N) sum_r |dn_out - dn_prev|^2)^{1/2}`.
    pub density_residual_l2: f64,
    /// Fresh certified maximum projected Sternheimer residual across all `(k, n)` (Hartree).
    pub max_sternheimer_residual_ha: f64,
    /// Fresh certified maximum occupied-gauge leakage `||P_v dpsi||_2` across all `(k, n)`.
    pub max_occupied_leakage: f64,
    /// Integrated induced charge `|Omega * dn_0(G=0)|` (zero at `q = 0` by gauge orthogonality).
    pub charge_neutrality_residual: f64,
    pub total_cg_iterations: usize,
    pub total_h_applications: usize,
}

fn l2_diff(a: &Array3<Complex64>, b: &Array3<Complex64>, volume_bohr3: f64) -> f64 {
    let n_pts = a.len() as f64;
    let sum_sq: f64 = a.iter().zip(b).map(|(x, y)| (*x - *y).norm_sqr()).sum();
    (volume_bohr3 * sum_sq / n_pts).sqrt()
}

/// Solve the self-consistent DFPT linear-response equations for atomic perturbation
/// `(kappa, alpha)` at wavevector `q`. Fails closed if Sternheimer CG or the DFPT
/// self-consistent loop does not converge.
#[allow(clippy::too_many_arguments)]
pub fn solve_mode_response(
    gs: &GroundStateContext,
    kq_map: &KqMapping,
    workspace: &mut ResponseWorkspace,
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    settings: &DfptSettings,
    kappa: usize,
    alpha: usize,
) -> Result<ModeResponse, ScfError> {
    if kappa >= gs.atoms.len() || alpha >= 3 {
        return Err(ScfError::InvalidInput(
            "dfpt response: atom index or Cartesian axis out of range",
        ));
    }

    let dims = gs.grid_dims;
    let volume = gs.cell.volume_bohr3();
    let sp_idx = gs.atom_species_index[kappa];
    let pot_kappa = potentials[sp_idx].potential;
    let tau_kappa = gs.atom_positions_bohr[kappa];

    // 1. Bare first-order local potential on the q-shifted density sphere (canonical FFT grid).
    let dv_loc_g = local_potential_derivative_fft_grid(
        &gs.cell,
        dims,
        Some(Hartree(4.0 * options.cutoff_hartree)),
        pot_kappa,
        tau_kappa,
        workspace.q_cart,
        alpha,
    )?;
    let mut dv_loc_r = Array3::zeros(dims);
    workspace
        .fft
        .to_real(&dv_loc_g, &mut dv_loc_r)
        .map_err(|e| ScfError::Numerical(format!("dfpt dV_loc FFT: {e}")))?;

    // 2. Bare first-order nonlocal RHS `dV_NL^{kappa, alpha}(q) |c_{n,k}>` for all (k, n).
    let n_k = gs.k_blocks.len();
    let n_occ = gs.n_occ;
    let mut dv_nl_psi: Vec<Vec<Vec<Complex64>>> = Vec::with_capacity(n_k);
    let mut dpsi: Vec<Vec<Vec<Complex64>>> = Vec::with_capacity(n_k);
    for ik in 0..n_k {
        let k_blk = &gs.k_blocks[ik];
        let kq_blk = kq_map.kq_block(gs, ik);
        let ng_kq = kq_blk.basis.vectors().len();
        let mut nl_k = Vec::with_capacity(n_occ);
        let mut dpsi_k = Vec::with_capacity(n_occ);
        for n in 0..n_occ {
            let mut vec_nl = vec![Complex64::default(); ng_kq];
            apply_nonlocal_derivative(
                k_blk.hamiltonian.nonlocal(),
                &k_blk.basis,
                kq_blk.hamiltonian.nonlocal(),
                &kq_blk.basis,
                kappa,
                alpha,
                k_blk.occupied_column(n),
                &mut vec_nl,
            )?;
            nl_k.push(vec_nl);
            dpsi_k.push(vec![Complex64::default(); ng_kq]);
        }
        dv_nl_psi.push(nl_k);
        dpsi.push(dpsi_k);
    }

    // 3. Self-consistent DFPT loop with complex Anderson mixing on induced density dn(r).
    // Mixing dn(r) (rather than dV_Hxc(r)) avoids O(n_0^{-2/3}) vacuum-tail amplification
    // of LDA f_xc(n_0) near DENSITY_THRESHOLD while keeping the fixed-point map identical.
    let mut dn_in = Array3::<Complex64>::zeros(dims);
    let mut dv_hxc_in = Array3::<Complex64>::zeros(dims);
    let mut dv_scf_r = Array3::<Complex64>::zeros(dims);
    let mut dn_out = Array3::<Complex64>::zeros(dims);
    let mut prod_r = Array3::<Complex64>::zeros(dims);
    let mut prod_g = Array3::<Complex64>::zeros(dims);
    let mut du_r = Array3::<Complex64>::zeros(dims);

    let mut mixer = ComplexAndersonMixer::new(settings.mixing_beta, settings.mixing_history);
    let mut has_warm_dpsi = false;
    let mut force_tight_cg = false;
    let mut prev_n_res = f64::INFINITY;
    let mut total_cg_iterations = 0usize;
    let mut total_h_applications = 0usize;

    let mut final_v_res = f64::INFINITY;
    let mut final_n_res = f64::INFINITY;
    let mut final_max_cg_res = f64::INFINITY;
    let mut final_max_leakage = f64::INFINITY;
    let mut final_dn_g = Array3::<Complex64>::zeros(dims);
    let mut final_dv_hxc_out = Array3::<Complex64>::zeros(dims);
    let mut converged = false;
    let mut iterations = 0usize;

    let tight_cg_tol = settings
        .sternheimer_tolerance_ha
        .min((settings.scf_tolerance * 1.0e-2).max(1.0e-13));

    for iter in 1..=settings.max_iterations {
        iterations = iter;
        for ((tot, &bare), &hxc) in dv_scf_r.iter_mut().zip(&dv_loc_r).zip(&dv_hxc_in) {
            *tot = bare + hxc;
        }

        let cg_tol = if force_tight_cg {
            tight_cg_tol
        } else if iter == 1 {
            (settings.scf_tolerance * 10.0)
                .min(1.0e-8)
                .max(tight_cg_tol)
        } else {
            (prev_n_res * 1.0e-2).min(1.0e-8).max(tight_cg_tol)
        };

        dn_out.fill(Complex64::default());
        let mut iter_max_cg_res = 0.0_f64;
        let mut iter_max_leakage = 0.0_f64;

        for ik in 0..n_k {
            let k_blk = &gs.k_blocks[ik];
            let kq_blk = kq_map.kq_block(gs, ik);
            let w_k = k_blk.point.weight;
            let density_prefactor = 4.0 * w_k / volume;
            let umklapp = workspace.umklapp_pos[ik].as_ref();

            for n in 0..n_occ {
                // Local RHS: exp(+i G_0 . r) * dV_SCF^q(r) * u_{n,k,fft}(r) -> gather in B(k').
                let u_nk_r = &workspace.u_fft[ik][n];
                if let Some(ph) = umklapp {
                    for (((dst, &v), &u), &p) in
                        prod_r.iter_mut().zip(&dv_scf_r).zip(u_nk_r).zip(ph)
                    {
                        *dst = v * u * p;
                    }
                } else {
                    for ((dst, &v), &u) in prod_r.iter_mut().zip(&dv_scf_r).zip(u_nk_r) {
                        *dst = v * u;
                    }
                }
                workspace
                    .fft
                    .to_reciprocal(&prod_r, &mut prod_g)
                    .map_err(|e| ScfError::Numerical(format!("dfpt RHS FFT: {e}")))?;
                let mut rhs_kq = kq_blk.grid.gather(&prod_g)?;
                for (r, &nl) in rhs_kq.iter_mut().zip(&dv_nl_psi[ik][n]) {
                    *r += nl;
                }

                // Solve projected Sternheimer equation at (k, k', n).
                let eps_nk = k_blk.eigenvalues[n];
                let alpha_shift = recommended_shift_alpha(
                    eps_nk,
                    kq_blk.valence_min_ha,
                    kq_blk.conduction_min_ha,
                );
                let op = ShiftedSternheimerOp::new(
                    &kq_blk.hamiltonian,
                    &kq_blk.occupied_projector,
                    eps_nk,
                    alpha_shift,
                )?;
                let precond = KineticPreconditioner::new(
                    kq_blk.hamiltonian.kinetic_diagonal(),
                    gs.v_eff_mean,
                    eps_nk,
                    kq_map.combined_indirect_gap_ha.max(0.5),
                )?;
                let guess = if has_warm_dpsi {
                    Some(dpsi[ik][n].as_slice())
                } else {
                    None
                };
                let sol = solve_sternheimer_cg(
                    &op,
                    &rhs_kq,
                    &precond,
                    guess,
                    SternheimerOptions {
                        tolerance_ha: cg_tol,
                        relative_tolerance: None,
                        max_iterations: settings.sternheimer_max_iterations,
                    },
                )?;
                total_cg_iterations += sol.iterations;
                total_h_applications += sol.h_applications;
                if !sol.converged {
                    return Err(ScfError::Numerical(format!(
                        "dfpt Sternheimer CG failed to converge (kappa={kappa}, axis={alpha}, iter={iter}, ik={ik}, n={n}, res={:e} Ha)",
                        sol.projected_residual
                    )));
                }
                iter_max_cg_res = iter_max_cg_res.max(sol.projected_residual);
                iter_max_leakage = iter_max_leakage.max(sol.occupied_leakage);
                dpsi[ik][n] = sol.dpsi;

                // Accumulate complex periodic induced density:
                // dn^q(r) += (4 w_k / Omega) * exp(-i G_0 . r) * u_{n,k,fft}^*(r) * du_{n,k',fft}(r).
                let scattered_du = kq_blk.grid.scatter(&dpsi[ik][n])?;
                workspace
                    .fft
                    .to_real(&scattered_du, &mut du_r)
                    .map_err(|e| ScfError::Numerical(format!("dfpt dpsi FFT: {e}")))?;

                if let Some(ph) = umklapp {
                    for (((dn, &u), &du), &p) in dn_out.iter_mut().zip(u_nk_r).zip(&du_r).zip(ph) {
                        *dn += density_prefactor * p.conj() * u.conj() * du;
                    }
                } else {
                    for ((dn, &u), &du) in dn_out.iter_mut().zip(u_nk_r).zip(&du_r) {
                        *dn += density_prefactor * u.conj() * du;
                    }
                }
            }
        }
        has_warm_dpsi = true;

        let (dn_g, dv_hxc_out) = workspace.evaluate_induced_hxc(&dn_out)?;
        let n_res = l2_diff(&dn_out, &dn_in, volume);
        let v_res = l2_diff(&dv_hxc_out, &dv_hxc_in, volume);
        let stalled = iter > 1 && n_res >= 0.9 * prev_n_res;

        final_v_res = v_res;
        final_n_res = n_res;
        final_max_cg_res = iter_max_cg_res;
        final_max_leakage = iter_max_leakage;
        final_dn_g = dn_g;
        final_dv_hxc_out = dv_hxc_out;
        prev_n_res = n_res;

        let scf_met = n_res <= settings.scf_tolerance;
        if scf_met {
            if iter_max_cg_res <= settings.sternheimer_tolerance_ha {
                converged = true;
                // Record final total dV_SCF using converged dv_hxc_out.
                for ((tot, &bare), &hxc) in
                    dv_scf_r.iter_mut().zip(&dv_loc_r).zip(&final_dv_hxc_out)
                {
                    *tot = bare + hxc;
                }
                break;
            }
            // One final tight pass at exact `settings.sternheimer_tolerance_ha`.
            force_tight_cg = true;
        } else if !force_tight_cg && (n_res <= 100.0 * settings.scf_tolerance || stalled) {
            force_tight_cg = true;
        }

        let in_slice = dn_in.as_slice().ok_or(ScfError::InvalidInput(
            "dfpt response: non-contiguous dn_in",
        ))?;
        let out_slice = dn_out.as_slice().ok_or(ScfError::InvalidInput(
            "dfpt response: non-contiguous dn_out",
        ))?;
        let next_dn = mixer.mix(in_slice, out_slice)?;
        dn_in
            .as_slice_mut()
            .expect("contiguous dn_in")
            .copy_from_slice(&next_dn);
        let (_, next_dv_hxc) = workspace.evaluate_induced_hxc(&dn_in)?;
        dv_hxc_in = next_dv_hxc;
    }

    if !converged {
        return Err(ScfError::Numerical(format!(
            "dfpt self-consistent response did not converge in {} iterations (kappa={kappa}, axis={alpha}, q={:?}, v_res={final_v_res:e}, n_res={final_n_res:e})",
            settings.max_iterations, workspace.q_wrapped
        )));
    }

    let charge_neutrality_residual = (volume * final_dn_g[(0, 0, 0)]).norm();

    Ok(ModeResponse {
        kappa,
        alpha,
        q_wrapped: workspace.q_wrapped,
        dn_r: dn_out,
        dn_g: final_dn_g,
        dv_loc_g,
        dv_hxc_r: final_dv_hxc_out,
        dv_scf_r,
        dv_nl_psi,
        dpsi,
        iterations,
        converged,
        potential_residual_l2: final_v_res,
        density_residual_l2: final_n_res,
        max_sternheimer_residual_ha: final_max_cg_res,
        max_occupied_leakage: final_max_leakage,
        charge_neutrality_residual,
        total_cg_iterations,
        total_h_applications,
    })
}
