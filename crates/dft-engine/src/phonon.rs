//! Native central finite-difference lattice dynamics (phonons) for Phase 1B.
//!
//! Computes second-order harmonic force constants in Hartree atomic units
//! (`Ha / Bohr^2`) by central Cartesian displacements (`+-delta`) through the
//! shared [`crate::ionic::ForceEvaluator`] contract, constructs the
//! mass-weighted dynamical matrix `D(q)` at Gamma (`1x1x1`) and verified
//! supercells (`N1 x N2 x N3`) using exact Wigner-Seitz minimum-image Fourier
//! interpolation, and diagonalizes both pre-ASR and post-ASR dynamical matrices
//! via `dft_numerics::linalg::hermitian_eigh` (`faer` sequential self-adjoint
//! eigensolver).
//!
//! # Scientific Conventions
//! - **Sign convention**: With atomic force `F_{j,beta} = -dE / du_{j,beta}`,
//!   the harmonic force-constant matrix is
//!   `Phi_{(i,alpha),(j,beta)} = d^2 E / (du_{i,alpha} du_{j,beta})
//!                             = -(F_{j,beta}(+delta_{i,alpha}) - F_{j,beta}(-delta_{i,alpha})) / (2 delta)`.
//! - **Dynamical matrix (C-type phase convention)**: For wavevector `q` in
//!   fractional coordinates of the primitive reciprocal lattice `B_p = 2 pi A_p^-T`,
//!   `D_{(kappa,alpha),(kappa',beta)}(q) = (1 / sqrt(m_kappa m_{kappa'})) *
//!    sum_{s in prim=kappa'} Phi_{(0,kappa,alpha),(s,beta)} *
//!    (1 / n_ws(kappa, s)) * sum_{R_ws in W(kappa, s)} exp(i 2 pi q . R_ws)`,
//!   where `R_ws = R_s + N * L` runs over all equidistant Wigner-Seitz shortest
//!   periodic images of supercell atom `s` relative to reference atom `(0, kappa)`.
//!   This convention is strictly periodic (`D(q + G) = D(q)`), strictly Hermitian
//!   (`D(q) = D(q)^dagger`) whenever `Phi = Phi^T` and `Phi` is supercell-translation
//!   invariant, exact at every commensurate `q`-point, and unitarily equivalent to
//!   the D-type convention `exp(i 2 pi q . (r_s - r_0))` (identical eigenvalues).
//! - **Imaginary modes**: Negative eigenvalues (`omega^2 < 0`) are NEVER clamped
//!   to zero or flipped positive. They are preserved verbatim with
//!   `eigenvalues_au2 < 0`, `is_imaginary = true`, and negative signed frequencies
//!   via [`dft_units::dynamics::signed_omega_au`].
//! - **No I/O or logging**: Pure numerical engine module; file output belongs
//!   strictly in `dft-cli`.

use crate::{
    ionic::{EvaluationTimings, ForceEvaluator, resolve_atomic_masses_amu},
    model::{ScfError, SpeciesPotential},
};
use dft_geometry::{Atom, Cell};
use dft_numerics::linalg::{ComplexMatrix, hermitian_eigh};
use dft_physics::data::Complex64;
use dft_units::dynamics::{
    amu_to_me, omega_au_to_cm_inv, omega_au_to_mev, omega_au_to_thz, signed_omega_au,
};
use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::time::Instant;

/// Default Cartesian finite-difference displacement amplitude in Bohr.
pub const DEFAULT_DISPLACEMENT_BOHR: f64 = 0.01;

/// Default maximum iterations for iterative acoustic sum rule projection.
pub const DEFAULT_ASR_MAX_ITERATIONS: usize = 200;

/// Default residual tolerance (`Ha / Bohr^2`) for iterative acoustic sum rule projection.
pub const DEFAULT_ASR_TOLERANCE_HA_BOHR2: f64 = 1.0e-12;

/// Tolerance for checking whether a reciprocal-space coordinate is an integer
/// (used by [`is_gamma_modulo_reciprocal`] and [`is_commensurate_q`]).
pub const Q_INTEGER_TOLERANCE: f64 = 1.0e-12;

/// Return `true` iff wavevector `q` (in fractional coordinates of the primitive
/// reciprocal lattice) is equivalent to Gamma modulo integer reciprocal lattice
/// vectors (`q in Z^3` within [`Q_INTEGER_TOLERANCE`]).
pub fn is_gamma_modulo_reciprocal(q: [f64; 3]) -> bool {
    q.iter()
        .all(|&c| c.is_finite() && (c - c.round()).abs() <= Q_INTEGER_TOLERANCE)
}

/// Return `true` iff wavevector `q` (in fractional coordinates of the primitive
/// reciprocal lattice) is commensurate with `supercell = [N1, N2, N3]`, i.e.,
/// `N_a * q_a in Z` within [`Q_INTEGER_TOLERANCE`] for every axis `a in 0..3`.
pub fn is_commensurate_q(q: [f64; 3], supercell: [usize; 3]) -> bool {
    if supercell.contains(&0) {
        return false;
    }
    (0..3).all(|a| {
        let scaled = (supercell[a] as f64) * q[a];
        scaled.is_finite() && (scaled - scaled.round()).abs() <= Q_INTEGER_TOLERANCE
    })
}

/// Distance tie tolerance multiplier (relative to `max(1.0, d_min)` in Bohr)
/// used to identify equidistant Wigner-Seitz boundary images.
const WS_DISTANCE_TIE_TOL: f64 = 1.0e-9;

/// Acoustic sum rule (ASR) enforcement mode for second-order force constants.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AsrMode {
    /// Do not enforce translational invariance on the force-constant matrix.
    None,
    /// Single symmetric row/column double-centering projection:
    /// `Phi_{Ia,Jb} <- Phi_{Ia,Jb} - r_bar_{Ia,b} - c_bar_{Jb,a} + g_bar_{a,b}`,
    /// which enforces `sum_J Phi_{Ia,Jb} = 0` and `sum_I Phi_{Ia,Jb} = 0` while
    /// preserving `Phi = Phi^T` and supercell lattice translational invariance.
    #[default]
    Simple,
    /// Alternating symmetrization (`0.5 * (Phi + Phi^T)`) and symmetric
    /// translational sum-rule projection until max residual `< tolerance` or
    /// `max_iterations` is reached.
    Iterative {
        max_iterations: usize,
        tolerance: f64,
    },
}

/// Configuration for native central finite-difference phonon calculations.
#[derive(Clone, Debug, PartialEq)]
pub struct PhononSettings {
    /// Cartesian displacement magnitude in Bohr (strictly positive finite; default `0.01`).
    pub displacement_bohr: f64,
    /// Supercell replication factors `[N1, N2, N3]` along primitive lattice vectors (`>= 1`).
    ///
    /// **Electronic `k`-mesh basis convention**: Every displaced SCF evaluation
    /// runs on the constructed supercell, so the electronic `k`-point mesh
    /// supplied to the [`ForceEvaluator`] is interpreted in the **supercell
    /// reciprocal basis** (`B_sc = 2 pi A_sc^-T`, `supercell_reciprocal`), not
    /// automatically folded from the primitive Brillouin zone.
    ///
    /// When `supercell == [1, 1, 1]`, only Gamma (modulo integer primitive
    /// reciprocal lattice vectors, `q in Z^3`) is permitted; non-Gamma
    /// `q_points` are rejected fail-closed before any force evaluation.
    pub supercell: [usize; 3],
    /// Acoustic sum rule enforcement mode.
    pub asr: AsrMode,
    /// Symmetrize force constants (`0.5 * (Phi + Phi^T)`) before dynamical-matrix
    /// assembly (default `true`). Raw asymmetry `max |Phi - Phi^T|` is always
    /// recorded before symmetrization.
    pub symmetrize_force_constants: bool,
    /// Requested reciprocal-space wavevectors in fractional coordinates of the
    /// primitive reciprocal lattice (default `vec![[0.0; 3]]`).
    pub q_points: Vec<[f64; 3]>,
    /// Reuse the equilibrium `IonicSeed` for every `+-delta` displacement without
    /// cross-contaminating displacements (default `true`).
    pub warm_start: bool,
    /// Explicit per-species atomic mass overrides in unified atomic mass units (`u` / amu).
    pub mass_overrides_amu: BTreeMap<String, f64>,
    /// Evaluate the undisplaced equilibrium configuration at `delta = 0` before
    /// displacements (default `true`; automatically performed when `warm_start` is true).
    pub evaluate_equilibrium: bool,
}

impl Default for PhononSettings {
    fn default() -> Self {
        Self {
            displacement_bohr: DEFAULT_DISPLACEMENT_BOHR,
            supercell: [1, 1, 1],
            asr: AsrMode::Simple,
            symmetrize_force_constants: true,
            q_points: vec![[0.0; 3]],
            warm_start: true,
            mass_overrides_amu: BTreeMap::new(),
            evaluate_equilibrium: true,
        }
    }
}

impl PhononSettings {
    /// Validate all phonon settings fail-closed before any force evaluation.
    pub fn validate(&self) -> Result<(), ScfError> {
        if !self.displacement_bohr.is_finite() || self.displacement_bohr <= 0.0 {
            return Err(ScfError::InvalidInput(
                "phonon: displacement_bohr must be finite and strictly positive",
            ));
        }
        if self.supercell.contains(&0) {
            return Err(ScfError::InvalidInput(
                "phonon: every supercell replication factor must be >= 1",
            ));
        }
        let sc_count = self.supercell[0]
            .checked_mul(self.supercell[1])
            .and_then(|v| v.checked_mul(self.supercell[2]))
            .ok_or(ScfError::InvalidInput(
                "phonon: supercell size overflows usize",
            ))?;
        if sc_count == 0 || self.supercell.iter().any(|&n| i32::try_from(n).is_err()) {
            return Err(ScfError::InvalidInput(
                "phonon: supercell dimension exceeds supported range",
            ));
        }
        if let AsrMode::Iterative {
            max_iterations,
            tolerance,
        } = self.asr
            && (max_iterations == 0 || !tolerance.is_finite() || tolerance <= 0.0)
        {
            return Err(ScfError::InvalidInput(
                "phonon: iterative ASR requires max_iterations >= 1 and finite positive tolerance",
            ));
        }
        if self.q_points.is_empty() {
            return Err(ScfError::InvalidInput(
                "phonon: at least one q-point is required",
            ));
        }
        if self
            .q_points
            .iter()
            .flatten()
            .any(|component| !component.is_finite())
        {
            return Err(ScfError::InvalidInput(
                "phonon: every q-point coordinate must be finite",
            ));
        }
        if self.supercell == [1, 1, 1]
            && self
                .q_points
                .iter()
                .any(|&q| !is_gamma_modulo_reciprocal(q))
        {
            return Err(ScfError::InvalidInput(
                "phonon: supercell = [1, 1, 1] (1x1x1) supports only Gamma (q in Z^3); non-Gamma q-points require a supercell with N_i > 1",
            ));
        }
        for &mass in self.mass_overrides_amu.values() {
            if !mass.is_finite() || mass <= 0.0 {
                return Err(ScfError::InvalidInput(
                    "phonon: every mass_overrides_amu entry must be finite and strictly positive",
                ));
            }
        }
        Ok(())
    }
}

/// Mapping metadata for a single atom in a constructed supercell.
#[derive(Clone, Debug, PartialEq)]
pub struct SupercellAtom {
    pub supercell_index: usize,
    pub prim_index: usize,
    pub cell_shift: [i32; 3],
    pub species: String,
    pub supercell_fractional: [f64; 3],
}

/// Equidistant Wigner-Seitz minimum-image primitive lattice shifts for one pair
/// `(reference atom (0, kappa), supercell atom s)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WignerSeitzPair {
    /// Primitive-lattice shift vectors `R_s + N * L` (integer multiples of the
    /// primitive lattice vectors `a_1, a_2, a_3`) attaining the minimum Euclidean
    /// separation under supercell periodicity.
    pub prim_shifts: Vec<[i32; 3]>,
}

/// Supercell geometry, primitive-to-supercell index map, and precomputed
/// Wigner-Seitz minimum-image shifts for Fourier interpolation.
#[derive(Clone, Debug)]
pub struct SupercellMap {
    pub supercell: [usize; 3],
    pub prim_cell: Cell,
    pub supercell_cell: Cell,
    pub prim_atoms: Vec<Atom>,
    pub supercell_atoms: Vec<Atom>,
    pub atom_map: Vec<SupercellAtom>,
    /// Supercell atom indices for the `N_prim` atoms residing in reference cell `[0, 0, 0]`.
    pub reference_atom_indices: Vec<usize>,
    lookup: Vec<usize>,
    ws_pairs: Vec<WignerSeitzPair>,
}

impl SupercellMap {
    /// Build an exact `N1 x N2 x N3` supercell from a primitive cell and atoms,
    /// placing reference cell `[0, 0, 0]` atoms first and precomputing all exact
    /// Wigner-Seitz minimum-image shifts (including equidistant boundary ties).
    pub fn build(
        prim_cell: &Cell,
        prim_atoms: &[Atom],
        supercell: [usize; 3],
    ) -> Result<Self, ScfError> {
        if prim_atoms.is_empty() {
            return Err(ScfError::InvalidInput(
                "phonon supercell: primitive atom list must not be empty",
            ));
        }
        if prim_atoms
            .iter()
            .flat_map(|a| a.fractional_position)
            .any(|x| !x.is_finite())
        {
            return Err(ScfError::NonFinite);
        }
        if supercell.contains(&0) {
            return Err(ScfError::InvalidInput(
                "phonon supercell: every replication factor must be >= 1",
            ));
        }
        let [n0, n1, n2] = supercell;
        let n_cells =
            n0.checked_mul(n1)
                .and_then(|v| v.checked_mul(n2))
                .ok_or(ScfError::InvalidInput(
                    "phonon supercell: cell count overflows usize",
                ))?;
        let n_prim = prim_atoms.len();
        let n_sc = n_prim.checked_mul(n_cells).ok_or(ScfError::InvalidInput(
            "phonon supercell: atom count overflows usize",
        ))?;
        if i32::try_from(n0).is_err() || i32::try_from(n1).is_err() || i32::try_from(n2).is_err() {
            return Err(ScfError::InvalidInput(
                "phonon supercell: replication factor exceeds i32::MAX",
            ));
        }

        // Supercell lattice A_sc has columns N_0 * a_1, N_1 * a_2, N_2 * a_3.
        let prim_cols = prim_cell.lattice_columns_bohr();
        let sc_cols = std::array::from_fn(|row| {
            [
                prim_cols[row][0] * n0 as f64,
                prim_cols[row][1] * n1 as f64,
                prim_cols[row][2] * n2 as f64,
            ]
        });
        let supercell_cell = Cell::from_matrix_columns_bohr(sc_cols).map_err(|e| {
            ScfError::Numerical(format!("phonon supercell: invalid supercell lattice: {e}"))
        })?;

        let mut supercell_atoms = Vec::with_capacity(n_sc);
        let mut atom_map = Vec::with_capacity(n_sc);
        let mut lookup = vec![0usize; n_sc];

        let mut sc_idx = 0usize;
        for r0 in 0..n0 {
            for r1 in 0..n1 {
                for r2 in 0..n2 {
                    let cell_shift = [r0 as i32, r1 as i32, r2 as i32];
                    for (prim_index, atom) in prim_atoms.iter().enumerate() {
                        let supercell_fractional = [
                            (atom.fractional_position[0] + r0 as f64) / n0 as f64,
                            (atom.fractional_position[1] + r1 as f64) / n1 as f64,
                            (atom.fractional_position[2] + r2 as f64) / n2 as f64,
                        ];
                        supercell_atoms.push(Atom::new(atom.species.clone(), supercell_fractional));
                        atom_map.push(SupercellAtom {
                            supercell_index: sc_idx,
                            prim_index,
                            cell_shift,
                            species: atom.species.clone(),
                            supercell_fractional,
                        });
                        let flat_key = ((r0 * n1 + r1) * n2 + r2) * n_prim + prim_index;
                        lookup[flat_key] = sc_idx;
                        sc_idx += 1;
                    }
                }
            }
        }
        let reference_atom_indices: Vec<usize> = (0..n_prim).collect();

        // Precompute exact Wigner-Seitz minimum-image shifts for every
        // (reference atom kappa in [0, 0, 0], supercell atom s).
        let prim_cart: Vec<[f64; 3]> = prim_atoms
            .iter()
            .map(|a| prim_cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();
        let sc_cart: Vec<[f64; 3]> = supercell_atoms
            .iter()
            .map(|a| supercell_cell.fractional_to_cartesian_bohr(a.fractional_position))
            .collect();

        // Row norms of A_sc^-1 = ||b_sc_d|| / (2 pi) give an exact Cauchy-Schwarz
        // bound on supercell lattice shift integers |Delta L_d| for any skewed cell.
        let b_sc = supercell_cell.reciprocal_columns_inverse_bohr();
        let inv_row_norms: [f64; 3] = std::array::from_fn(|d| {
            let norm_sq = b_sc[0][d].powi(2) + b_sc[1][d].powi(2) + b_sc[2][d].powi(2);
            norm_sq.sqrt() / TAU
        });

        let mut ws_pairs = Vec::with_capacity(n_prim * n_sc);
        for &r_i in &prim_cart {
            for (s, &r_j) in sc_cart.iter().enumerate() {
                let d_raw = [r_j[0] - r_i[0], r_j[1] - r_i[1], r_j[2] - r_i[2]];
                let g = supercell_cell.cartesian_bohr_to_fractional(d_raw);
                let l0 = [
                    -g[0].round() as i32,
                    -g[1].round() as i32,
                    -g[2].round() as i32,
                ];
                let g0 = [
                    g[0] + l0[0] as f64,
                    g[1] + l0[1] as f64,
                    g[2] + l0[2] as f64,
                ];
                let d0 = supercell_cell.fractional_to_cartesian_bohr(g0);
                let r_max = (d0[0] * d0[0] + d0[1] * d0[1] + d0[2] * d0[2]).sqrt();

                let bounds: [i32; 3] = std::array::from_fn(|d| {
                    let b = (inv_row_norms[d] * (r_max + WS_DISTANCE_TIE_TOL) + g0[d].abs()).ceil();
                    if !b.is_finite() || b > 128.0 {
                        // Guard against extreme pathological cells; 128 covers any valid crystal cell.
                        128
                    } else {
                        (b as i32).max(1) + 1
                    }
                });

                let mut min_dist = f64::INFINITY;
                let mut candidates: Vec<([i32; 3], f64)> = Vec::new();
                for dl0 in -bounds[0]..=bounds[0] {
                    for dl1 in -bounds[1]..=bounds[1] {
                        for dl2 in -bounds[2]..=bounds[2] {
                            let gf = [g0[0] + dl0 as f64, g0[1] + dl1 as f64, g0[2] + dl2 as f64];
                            let dv = supercell_cell.fractional_to_cartesian_bohr(gf);
                            let dist = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                            let l = [l0[0] + dl0, l0[1] + dl1, l0[2] + dl2];
                            if dist < min_dist {
                                min_dist = dist;
                            }
                            candidates.push((l, dist));
                        }
                    }
                }
                let cutoff = min_dist + WS_DISTANCE_TIE_TOL * min_dist.max(1.0);
                let r_s = atom_map[s].cell_shift;
                let mut prim_shifts: Vec<[i32; 3]> = candidates
                    .into_iter()
                    .filter(|&(_, dist)| dist <= cutoff)
                    .map(|(l, _)| {
                        [
                            r_s[0] + (n0 as i32) * l[0],
                            r_s[1] + (n1 as i32) * l[1],
                            r_s[2] + (n2 as i32) * l[2],
                        ]
                    })
                    .collect();
                prim_shifts.sort_unstable();
                prim_shifts.dedup();
                if prim_shifts.is_empty() {
                    return Err(ScfError::Numerical(
                        "phonon supercell: failed to determine Wigner-Seitz minimum image"
                            .to_string(),
                    ));
                }
                ws_pairs.push(WignerSeitzPair { prim_shifts });
            }
        }

        Ok(Self {
            supercell,
            prim_cell: prim_cell.clone(),
            supercell_cell,
            prim_atoms: prim_atoms.to_vec(),
            supercell_atoms,
            atom_map,
            reference_atom_indices,
            lookup,
            ws_pairs,
        })
    }

    /// Number of primitive cells `N1 * N2 * N3` in the supercell.
    #[inline]
    pub fn supercell_size(&self) -> usize {
        self.supercell[0] * self.supercell[1] * self.supercell[2]
    }

    /// Number of atoms in the primitive cell.
    #[inline]
    pub fn n_prim(&self) -> usize {
        self.prim_atoms.len()
    }

    /// Total number of atoms in the supercell (`N_prim * N1 * N2 * N3`).
    #[inline]
    pub fn n_supercell(&self) -> usize {
        self.supercell_atoms.len()
    }

    /// Look up the supercell atom index for `(prim_index, cell_shift)` wrapping
    /// `cell_shift` periodically modulo `supercell`.
    #[inline]
    pub fn supercell_index(&self, prim_index: usize, cell_shift: [i32; 3]) -> usize {
        let r0 = cell_shift[0].rem_euclid(self.supercell[0] as i32) as usize;
        let r1 = cell_shift[1].rem_euclid(self.supercell[1] as i32) as usize;
        let r2 = cell_shift[2].rem_euclid(self.supercell[2] as i32) as usize;
        let key =
            ((r0 * self.supercell[1] + r1) * self.supercell[2] + r2) * self.n_prim() + prim_index;
        self.lookup[key]
    }

    /// Precomputed Wigner-Seitz minimum-image shifts from reference atom
    /// `(0, prim_kappa)` to supercell atom `supercell_s`.
    #[inline]
    pub fn ws_pair(&self, prim_kappa: usize, supercell_s: usize) -> &WignerSeitzPair {
        &self.ws_pairs[prim_kappa * self.n_supercell() + supercell_s]
    }
}

/// Diagonalized phonon spectrum and eigenvectors at a single `q`-point.
#[derive(Clone, Debug)]
pub struct PhononModeSet {
    /// Signed dynamical-matrix eigenvalues `omega^2` in `(E_h / hbar)^2` (`a.u.^-2`),
    /// sorted ascending. Negative values are preserved verbatim.
    pub eigenvalues_au2: Vec<f64>,
    /// Signed angular frequencies in Hartree atomic units (`E_h / hbar`).
    /// Negative for imaginary modes (`eigenvalues_au2 < 0`).
    pub angular_frequencies_au: Vec<f64>,
    /// Signed ordinary frequencies `nu = omega / (2 pi)` in THz.
    /// Negative for imaginary modes.
    pub frequencies_thz: Vec<f64>,
    /// Signed spectroscopic wavenumbers in `cm^-1`.
    /// Negative for imaginary modes.
    pub frequencies_cm_inv: Vec<f64>,
    /// Signed phonon energies `hbar * omega` in meV.
    /// Negative for imaginary modes.
    pub frequencies_mev: Vec<f64>,
    /// True strictly when `eigenvalues_au2[m] < 0.0`.
    pub is_imaginary: Vec<bool>,
    /// Orthonormal mass-weighted eigenvectors indexed `[mode][prim_atom][axis]`.
    pub eigenvectors: Vec<Vec<[Complex64; 3]>>,
    /// Entrywise Hermiticity defect `max_{p,q} |D_{pq} - D_{qp}^*|` before diagonalization.
    pub hermiticity_defect: f64,
}

/// Phonon eigenvalues and eigenvectors at one wavevector `q`, comparing raw
/// (pre-ASR) and post-ASR dynamical matrices.
#[derive(Clone, Debug)]
pub struct QPointPhonons {
    /// Wavevector in fractional coordinates of the primitive reciprocal lattice.
    pub q_fractional: [f64; 3],
    /// `true` iff `q_fractional` is commensurate with `settings.supercell`
    /// (`N_a * q_a in Z` for all `a in 0..3`); `false` when `D(q)` uses
    /// Wigner-Seitz Fourier interpolation between commensurate grid points.
    pub is_commensurate: bool,
    /// Spectrum from pre-ASR force constants.
    pub raw: PhononModeSet,
    /// Spectrum from post-ASR force constants.
    pub asr: PhononModeSet,
}

/// Wall-clock breakdown of a finite-difference phonon calculation (observation
/// only; never affects force constants or eigenvalues).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhononTimings {
    /// Total wall seconds inside `run_fd_phonons_with_timings`.
    pub total_s: f64,
    /// Supercell construction, mass resolution, and Wigner-Seitz table build.
    pub supercell_setup_s: f64,
    /// Equilibrium `ForceEvaluator` wall seconds (`0.0` if skipped).
    pub equilibrium_eval_s: f64,
    /// Sum of all displaced `ForceEvaluator` wall seconds.
    pub displacements_eval_s: f64,
    /// Raw force-constant matrix assembly, translational expansion, and ASR.
    pub force_constants_s: f64,
    /// Dynamical matrix construction and Hermitian diagonalization across all q-points.
    pub dynamical_and_evd_s: f64,
}

/// Per-displacement timing metadata paired with [`DisplacementRecord`] inside
/// [`PhononTimingReport`].
#[derive(Clone, Debug, PartialEq)]
pub struct DisplacementTimingRecord {
    pub displaced_atom_index: usize,
    pub axis: usize,
    pub sign: i8,
    pub scf_iterations: usize,
    pub verified: bool,
    pub timings: Option<EvaluationTimings>,
}

/// Full observation-only timing report returned by [`run_fd_phonons_with_timings`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhononTimingReport {
    /// Top-level wall-clock phase timings for the phonon run.
    pub timings: PhononTimings,
    /// Equilibrium per-evaluation timing breakdown, if available.
    pub equilibrium: Option<EvaluationTimings>,
    /// Per-displacement timing breakdowns in evaluation order.
    pub displacements: Vec<DisplacementTimingRecord>,
}

/// Additive wrapper pairing an unchanged [`PhononResult`] with its
/// observation-only [`PhononTimingReport`].
#[derive(Clone, Debug)]
pub struct PhononRunWithTimings {
    pub result: PhononResult,
    pub timings: PhononTimingReport,
}

/// Provenance record for a single displaced-geometry evaluation.
#[derive(Clone, Debug)]
pub struct DisplacementRecord {
    pub displaced_atom_index: usize,
    pub axis: usize,
    pub sign: i8,
    pub displacement_bohr: f64,
    pub potential_energy_ha: f64,
    pub max_force_ha_bohr: f64,
    pub scf_iterations: usize,
    pub verified: bool,
}

/// Full output of a central finite-difference phonon calculation.
#[derive(Clone, Debug)]
pub struct PhononResult {
    pub settings: PhononSettings,
    pub supercell_map: SupercellMap,
    /// Primitive-cell atomic masses in unified atomic mass units (`u` / amu).
    pub prim_masses_amu: Vec<f64>,
    /// Primitive-cell atomic masses in electron masses (`m_e`).
    pub prim_masses_me: Vec<f64>,
    /// Equilibrium potential energy in Hartree, if evaluated.
    pub equilibrium_energy_ha: Option<f64>,
    /// Equilibrium maximum atomic force norm `max_i |F_i|` in `Ha / Bohr`, if evaluated.
    pub equilibrium_max_force_ha_bohr: Option<f64>,
    /// Equilibrium SCF iteration count, if evaluated.
    pub equilibrium_scf_iterations: Option<usize>,
    /// Total `ForceEvaluator` calls executed.
    pub total_evaluations: usize,
    /// Per-displacement evaluation metadata.
    pub displacements: Vec<DisplacementRecord>,
    /// Full `3*N_sc x 3*N_sc` raw force-constant matrix in `Ha / Bohr^2`,
    /// BEFORE symmetrization and BEFORE ASR.
    pub raw_force_constants_ha_bohr2: Vec<Vec<f64>>,
    /// Full `3*N_sc x 3*N_sc` post-symmetrization and post-ASR force-constant
    /// matrix in `Ha / Bohr^2`.
    pub asr_force_constants_ha_bohr2: Vec<Vec<f64>>,
    /// Raw asymmetry `max_{p,q} |Phi_raw[p][q] - Phi_raw[q][p]|` in `Ha / Bohr^2`
    /// recorded BEFORE symmetrization.
    pub asymmetry_max_ha_bohr2: f64,
    /// Translational sum-rule violation `max(max_row_sum, max_col_sum)` of
    /// `raw_force_constants_ha_bohr2` in `Ha / Bohr^2`.
    pub asr_residual_before_ha_bohr2: f64,
    /// Translational sum-rule violation `max(max_row_sum, max_col_sum)` of
    /// `asr_force_constants_ha_bohr2` in `Ha / Bohr^2`.
    pub asr_residual_after_ha_bohr2: f64,
    /// Force-constant asymmetry `max_{p,q} |Phi_asr[p][q] - Phi_asr[q][p]|`
    /// after symmetrization/ASR in `Ha / Bohr^2`.
    pub asr_asymmetry_after_ha_bohr2: f64,
    /// Number of ASR projection iterations applied.
    pub asr_iterations: usize,
    /// Whether the requested ASR projection converged (`true` for `AsrMode::None`
    /// and `AsrMode::Simple`; for `AsrMode::Iterative`, `true` iff
    /// `asr_residual_after_ha_bohr2 <= tolerance && (!symmetrize || asr_asymmetry_after_ha_bohr2 <= tolerance)`).
    pub asr_converged: bool,
    /// Diagonalized phonon spectra at every requested `q`-point (both raw and post-ASR).
    pub q_results: Vec<QPointPhonons>,
}

/// Compute `max_{p,q} |Phi[p][q] - Phi[q][p]|` for a square force-constant matrix.
pub fn force_constant_asymmetry(phi: &[Vec<f64>]) -> f64 {
    let mut max_asym = 0.0_f64;
    for (i, row) in phi.iter().enumerate() {
        for (j, other) in phi.iter().enumerate().skip(i + 1) {
            max_asym = max_asym.max((row[j] - other[i]).abs());
        }
    }
    max_asym
}

/// Compute the maximum translational acoustic sum rule violation:
/// `max_{I,alpha,beta} max(|sum_J Phi_{Ia,Jb}|, |sum_J Phi_{Ja,Ib}|)`.
pub fn asr_residual(phi: &[Vec<f64>]) -> f64 {
    let dim = phi.len();
    if dim == 0 || !dim.is_multiple_of(3) {
        return f64::NAN;
    }
    let n_atoms = dim / 3;
    let mut max_res = 0.0_f64;
    for i in 0..n_atoms {
        for a in 0..3 {
            for b in 0..3 {
                let mut row_sum = 0.0_f64;
                let mut col_sum = 0.0_f64;
                for j in 0..n_atoms {
                    row_sum += phi[3 * i + a][3 * j + b];
                    col_sum += phi[3 * j + a][3 * i + b];
                }
                max_res = max_res.max(row_sum.abs()).max(col_sum.abs());
            }
        }
    }
    max_res
}

/// Return the symmetrized matrix `0.5 * (Phi + Phi^T)`.
pub fn symmetrize_force_constants(phi: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = phi.len();
    let mut out = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        out[i][i] = phi[i][i];
        for j in (i + 1)..n {
            let v = 0.5 * (phi[i][j] + phi[j][i]);
            out[i][j] = v;
            out[j][i] = v;
        }
    }
    out
}

/// Apply one pass of symmetric row/column double-centering so every
/// `(alpha, beta)` atom-block satisfies `sum_J Phi_{Ia,Jb} = 0` and
/// `sum_I Phi_{Ia,Jb} = 0` while preserving `Phi = Phi^T` and supercell
/// lattice translational invariance.
fn double_center_asr_in_place(phi: &mut [Vec<f64>]) {
    let dim = phi.len();
    let n_atoms = dim / 3;
    if n_atoms == 0 {
        return;
    }
    let inv_n = 1.0 / (n_atoms as f64);
    let mut row_mean = vec![0.0_f64; n_atoms];
    let mut col_mean = vec![0.0_f64; n_atoms];
    for a in 0..3 {
        for b in 0..3 {
            let mut grand_sum = 0.0_f64;
            for i in 0..n_atoms {
                let mut rs = 0.0_f64;
                let mut cs = 0.0_f64;
                for j in 0..n_atoms {
                    rs += phi[3 * i + a][3 * j + b];
                    cs += phi[3 * j + a][3 * i + b];
                }
                row_mean[i] = rs * inv_n;
                col_mean[i] = cs * inv_n;
                grand_sum += rs;
            }
            let grand_mean = grand_sum * inv_n * inv_n;
            for i in 0..n_atoms {
                for j in 0..n_atoms {
                    phi[3 * i + a][3 * j + b] -= row_mean[i] + col_mean[j] - grand_mean;
                }
            }
        }
    }
}

/// Detailed outcome of acoustic sum rule enforcement on a force-constant matrix.
#[derive(Clone, Debug)]
pub struct AsrApplication {
    /// Post-ASR (and optionally post-symmetrization) `3*N_sc x 3*N_sc` force-constant matrix.
    pub force_constants_ha_bohr2: Vec<Vec<f64>>,
    /// Number of ASR projection iterations applied (`0` for `None`, `1` for `Simple`).
    pub iterations: usize,
    /// Translational sum-rule residual after projection (`Ha / Bohr^2`).
    pub residual_after_ha_bohr2: f64,
    /// Force-constant asymmetry `max |Phi - Phi^T|` after projection (`Ha / Bohr^2`).
    pub asymmetry_after_ha_bohr2: f64,
    /// Whether the requested ASR mode converged (`true` for `None`/`Simple`; for
    /// `Iterative`, `true` iff `residual_after_ha_bohr2 <= tolerance && (!symmetrize || asymmetry_after_ha_bohr2 <= tolerance)`).
    pub converged: bool,
}

/// Apply the requested acoustic sum rule (and optional symmetrization) to a
/// `3*N_sc x 3*N_sc` force-constant matrix, returning full convergence diagnostics.
pub fn apply_asr_detailed(
    phi: &[Vec<f64>],
    mode: AsrMode,
    symmetrize: bool,
) -> Result<AsrApplication, ScfError> {
    let dim = phi.len();
    if dim == 0 || !dim.is_multiple_of(3) || phi.iter().any(|row| row.len() != dim) {
        return Err(ScfError::InvalidInput(
            "phonon ASR: force-constant matrix must be non-empty square of size 3*N",
        ));
    }
    if phi.iter().flatten().any(|v| !v.is_finite()) {
        return Err(ScfError::NonFinite);
    }

    match mode {
        AsrMode::None => {
            let out = if symmetrize {
                symmetrize_force_constants(phi)
            } else {
                phi.to_vec()
            };
            let residual_after_ha_bohr2 = asr_residual(&out);
            let asymmetry_after_ha_bohr2 = force_constant_asymmetry(&out);
            Ok(AsrApplication {
                force_constants_ha_bohr2: out,
                iterations: 0,
                residual_after_ha_bohr2,
                asymmetry_after_ha_bohr2,
                converged: true,
            })
        }
        AsrMode::Simple => {
            let mut out = if symmetrize {
                symmetrize_force_constants(phi)
            } else {
                phi.to_vec()
            };
            double_center_asr_in_place(&mut out);
            if symmetrize {
                out = symmetrize_force_constants(&out);
            }
            let residual_after_ha_bohr2 = asr_residual(&out);
            let asymmetry_after_ha_bohr2 = force_constant_asymmetry(&out);
            Ok(AsrApplication {
                force_constants_ha_bohr2: out,
                iterations: 1,
                residual_after_ha_bohr2,
                asymmetry_after_ha_bohr2,
                converged: true,
            })
        }
        AsrMode::Iterative {
            max_iterations,
            tolerance,
        } => {
            if max_iterations == 0 || !tolerance.is_finite() || tolerance <= 0.0 {
                return Err(ScfError::InvalidInput(
                    "phonon ASR: iterative mode requires max_iterations >= 1 and finite positive tolerance",
                ));
            }
            let mut out = phi.to_vec();
            let mut iters = 0usize;
            let mut final_residual = asr_residual(&out);
            let mut final_asym = force_constant_asymmetry(&out);
            let mut converged = false;
            for iter in 1..=max_iterations {
                iters = iter;
                if symmetrize {
                    out = symmetrize_force_constants(&out);
                }
                double_center_asr_in_place(&mut out);
                if symmetrize {
                    out = symmetrize_force_constants(&out);
                }
                final_residual = asr_residual(&out);
                final_asym = force_constant_asymmetry(&out);
                if final_residual <= tolerance && (!symmetrize || final_asym <= tolerance) {
                    converged = true;
                    break;
                }
            }
            Ok(AsrApplication {
                force_constants_ha_bohr2: out,
                iterations: iters,
                residual_after_ha_bohr2: final_residual,
                asymmetry_after_ha_bohr2: final_asym,
                converged,
            })
        }
    }
}

/// Apply the requested acoustic sum rule (and optional symmetrization) to a
/// `3*N_sc x 3*N_sc` force-constant matrix. Returns `(projected_phi, iterations)`.
pub fn apply_asr(
    phi: &[Vec<f64>],
    mode: AsrMode,
    symmetrize: bool,
) -> Result<(Vec<Vec<f64>>, usize), ScfError> {
    let app = apply_asr_detailed(phi, mode, symmetrize)?;
    Ok((app.force_constants_ha_bohr2, app.iterations))
}

/// Assemble the `3*N_prim x 3*N_prim` mass-weighted dynamical matrix `D(q)` in
/// atomic units (`a.u.^-2`) using the C-type Wigner-Seitz minimum-image
/// Fourier convention:
/// `D_{(kappa,a),(kappa',b)}(q) = (1 / sqrt(m_k m_k')) * sum_{s in prim=kappa'}
///  Phi_{(0,kappa,a),(s,b)} * (1 / n_ws) * sum_{R_ws in W(kappa, s)} exp(i 2 pi q . R_ws)`.
pub fn build_dynamical_matrix(
    map: &SupercellMap,
    phi: &[Vec<f64>],
    prim_masses_me: &[f64],
    q_fractional: [f64; 3],
) -> Result<ComplexMatrix, ScfError> {
    let n_prim = map.n_prim();
    let n_sc = map.n_supercell();
    let dim_sc = 3 * n_sc;
    if prim_masses_me.len() != n_prim || prim_masses_me.iter().any(|&m| !m.is_finite() || m <= 0.0)
    {
        return Err(ScfError::InvalidInput(
            "phonon dynamical matrix: primitive masses must match N_prim and be finite positive",
        ));
    }
    if phi.len() != dim_sc || phi.iter().any(|row| row.len() != dim_sc) {
        return Err(ScfError::InvalidInput(
            "phonon dynamical matrix: force-constant matrix shape does not match supercell",
        ));
    }
    if q_fractional.iter().any(|x| !x.is_finite()) {
        return Err(ScfError::NonFinite);
    }

    let dim_prim = 3 * n_prim;
    let mut d_mat = ComplexMatrix::zeros(dim_prim, dim_prim)
        .map_err(|e| ScfError::Numerical(format!("phonon dynamical matrix: {e}")))?;

    for kappa in 0..n_prim {
        let i_ref = map.reference_atom_indices[kappa];
        let m_k = prim_masses_me[kappa];
        for s in 0..n_sc {
            let kappa_p = map.atom_map[s].prim_index;
            let inv_sqrt_m = 1.0 / (m_k * prim_masses_me[kappa_p]).sqrt();
            let ws = map.ws_pair(kappa, s);
            let mut phase_sum = Complex64::new(0.0, 0.0);
            for &r_prim in &ws.prim_shifts {
                let angle = TAU
                    * (q_fractional[0] * r_prim[0] as f64
                        + q_fractional[1] * r_prim[1] as f64
                        + q_fractional[2] * r_prim[2] as f64);
                let (sin_a, cos_a) = angle.sin_cos();
                phase_sum += Complex64::new(cos_a, sin_a);
            }
            let weight = (phase_sum / (ws.prim_shifts.len() as f64)) * inv_sqrt_m;
            for a in 0..3 {
                let row_phi = 3 * i_ref + a;
                let row_d = 3 * kappa + a;
                for b in 0..3 {
                    let fc = phi[row_phi][3 * s + b];
                    if !fc.is_finite() {
                        return Err(ScfError::NonFinite);
                    }
                    d_mat[(row_d, 3 * kappa_p + b)] += weight * fc;
                }
            }
        }
    }

    Ok(d_mat)
}

/// Diagonalize a Hermitian `3*N_prim x 3*N_prim` dynamical matrix using
/// `dft_numerics::linalg::hermitian_eigh` (`faer` sequential self-adjoint EVD),
/// preserving all negative eigenvalues (`omega^2 < 0`) verbatim as negative
/// signed frequencies with `is_imaginary = true`.
pub fn diagonalize_dynamical_matrix(d_mat: &ComplexMatrix) -> Result<PhononModeSet, ScfError> {
    let dim = d_mat.rows();
    if dim == 0 || dim != d_mat.cols() || !dim.is_multiple_of(3) {
        return Err(ScfError::InvalidInput(
            "phonon diagonalization: dynamical matrix must be non-empty square of size 3*N_prim",
        ));
    }
    let n_prim = dim / 3;

    let mut hermiticity_defect = 0.0_f64;
    for j in 0..dim {
        for i in 0..=j {
            let diff = (d_mat[(i, j)] - d_mat[(j, i)].conj()).norm();
            if !diff.is_finite() {
                return Err(ScfError::NonFinite);
            }
            hermiticity_defect = hermiticity_defect.max(diff);
        }
    }

    let (eigenvalues_au2, vec_mat) = hermitian_eigh(d_mat)
        .map_err(|e| ScfError::Numerical(format!("phonon eigensolver: {e}")))?;

    let mut angular_frequencies_au = Vec::with_capacity(dim);
    let mut frequencies_thz = Vec::with_capacity(dim);
    let mut frequencies_cm_inv = Vec::with_capacity(dim);
    let mut frequencies_mev = Vec::with_capacity(dim);
    let mut is_imaginary = Vec::with_capacity(dim);
    let mut eigenvectors = Vec::with_capacity(dim);

    for (mode, &lam) in eigenvalues_au2.iter().enumerate() {
        if !lam.is_finite() {
            return Err(ScfError::NonFinite);
        }
        // NEVER clamp negative eigenvalues: preserve imaginary modes verbatim.
        let omega_au = signed_omega_au(lam);
        angular_frequencies_au.push(omega_au);
        frequencies_thz.push(omega_au_to_thz(omega_au));
        frequencies_cm_inv.push(omega_au_to_cm_inv(omega_au));
        frequencies_mev.push(omega_au_to_mev(omega_au));
        is_imaginary.push(lam < 0.0);

        let col = vec_mat.column(mode);
        let mut mode_vec = Vec::with_capacity(n_prim);
        for kappa in 0..n_prim {
            mode_vec.push([col[3 * kappa], col[3 * kappa + 1], col[3 * kappa + 2]]);
        }
        eigenvectors.push(mode_vec);
    }

    Ok(PhononModeSet {
        eigenvalues_au2,
        angular_frequencies_au,
        frequencies_thz,
        frequencies_cm_inv,
        frequencies_mev,
        is_imaginary,
        eigenvectors,
        hermiticity_defect,
    })
}

fn max_atomic_force_norm(forces: &[[f64; 3]]) -> f64 {
    forces
        .iter()
        .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
        .fold(0.0_f64, f64::max)
}

/// Run a central finite-difference phonon calculation displacing only the
/// `N_prim` atoms in reference cell `[0, 0, 0]` (`6 * N_prim` force evaluations)
/// and expanding the full supercell force-constant matrix by exact supercell
/// lattice translation.
pub fn run_fd_phonons<E: ForceEvaluator>(
    evaluator: &mut E,
    prim_cell: &Cell,
    prim_atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    settings: &PhononSettings,
) -> Result<PhononResult, ScfError> {
    run_fd_phonons_impl(
        evaluator, prim_cell, prim_atoms, potentials, settings, false, false,
    )
    .map(|(result, _)| result)
}

/// Opt-in timing wrapper around [`run_fd_phonons`] that returns the unchanged
/// [`PhononResult`] alongside its observation-only [`PhononTimingReport`].
pub fn run_fd_phonons_with_timings<E: ForceEvaluator>(
    evaluator: &mut E,
    prim_cell: &Cell,
    prim_atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    settings: &PhononSettings,
) -> Result<PhononRunWithTimings, ScfError> {
    let (result, timings) = run_fd_phonons_impl(
        evaluator, prim_cell, prim_atoms, potentials, settings, false, true,
    )?;
    Ok(PhononRunWithTimings {
        result,
        timings: timings.expect("timed phonon run must populate PhononTimingReport"),
    })
}

/// Run a central finite-difference phonon calculation displacing EVERY atom in
/// the supercell (`6 * N_prim * S` force evaluations) without translational
/// copy. Intended primarily for verifying exact equivalence against the
/// `6 * N_prim` translational-reduction path in [`run_fd_phonons`].
pub fn run_fd_phonons_full_supercell<E: ForceEvaluator>(
    evaluator: &mut E,
    prim_cell: &Cell,
    prim_atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    settings: &PhononSettings,
) -> Result<PhononResult, ScfError> {
    run_fd_phonons_impl(
        evaluator, prim_cell, prim_atoms, potentials, settings, true, false,
    )
    .map(|(result, _)| result)
}

fn run_fd_phonons_impl<E: ForceEvaluator>(
    evaluator: &mut E,
    prim_cell: &Cell,
    prim_atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    settings: &PhononSettings,
    displace_all_supercell_atoms: bool,
    collect_timings: bool,
) -> Result<(PhononResult, Option<PhononTimingReport>), ScfError> {
    let total_clock = collect_timings.then(Instant::now);
    let setup_clock = collect_timings.then(Instant::now);
    settings.validate()?;
    let prim_masses_amu =
        resolve_atomic_masses_amu(prim_atoms, potentials, &settings.mass_overrides_amu)?;
    let prim_masses_me: Vec<f64> = prim_masses_amu.iter().map(|&m| amu_to_me(m)).collect();
    let map = SupercellMap::build(prim_cell, prim_atoms, settings.supercell)?;
    let supercell_setup_s = setup_clock.map_or(0.0, |c| c.elapsed().as_secs_f64());

    let n_sc = map.n_supercell();
    let dim_sc = 3 * n_sc;
    let delta = settings.displacement_bohr;
    let inv_two_delta = 1.0 / (2.0 * delta);

    let mut total_evaluations = 0usize;
    let mut equilibrium_eval_s = 0.0_f64;
    let (
        equilibrium_energy_ha,
        equilibrium_max_force_ha_bohr,
        equilibrium_scf_iterations,
        equilibrium_timings,
        eq_seed,
    ) = if settings.evaluate_equilibrium || settings.warm_start {
        let eq_clock = collect_timings.then(Instant::now);
        let (eq, eq_timings) = if collect_timings {
            evaluator.evaluate_with_timings(&map.supercell_cell, &map.supercell_atoms, None)?
        } else {
            (
                evaluator.evaluate(&map.supercell_cell, &map.supercell_atoms, None)?,
                None,
            )
        };
        if let Some(clock) = eq_clock {
            equilibrium_eval_s = clock.elapsed().as_secs_f64();
        }
        if eq.forces_ha_bohr.len() != n_sc {
            return Err(ScfError::InvalidInput(
                "phonon: evaluator force vector length does not match supercell atom count",
            ));
        }
        total_evaluations += 1;
        let eq_seed = if settings.warm_start { eq.seed } else { None };
        (
            Some(eq.potential_energy_ha),
            Some(max_atomic_force_norm(&eq.forces_ha_bohr)),
            Some(eq.scf_iterations),
            eq_timings,
            eq_seed,
        )
    } else {
        (None, None, None, None, None)
    };

    let displaced_atoms: Vec<usize> = if displace_all_supercell_atoms {
        (0..n_sc).collect()
    } else {
        map.reference_atom_indices.clone()
    };

    let mut raw_phi = vec![vec![0.0_f64; dim_sc]; dim_sc];
    let mut displacements = Vec::with_capacity(displaced_atoms.len() * 6);
    let mut displacement_timings = if collect_timings {
        Vec::with_capacity(displaced_atoms.len() * 6)
    } else {
        Vec::new()
    };
    let mut displacements_eval_s = 0.0_f64;
    let mut force_constants_s = 0.0_f64;

    for &atom_idx in &displaced_atoms {
        for axis in 0..3 {
            let mut cart_shift = [0.0_f64; 3];
            cart_shift[axis] = delta;
            let frac_shift = map.supercell_cell.cartesian_bohr_to_fractional(cart_shift);

            // +delta evaluation (reusing equilibrium seed only, never cross-contaminating)
            let mut atoms_plus = map.supercell_atoms.clone();
            for (pos, &shift) in atoms_plus[atom_idx]
                .fractional_position
                .iter_mut()
                .zip(&frac_shift)
            {
                *pos += shift;
            }
            let plus_clock = collect_timings.then(Instant::now);
            let (eval_plus, plus_timings) = if collect_timings {
                evaluator.evaluate_with_timings(
                    &map.supercell_cell,
                    &atoms_plus,
                    eq_seed.as_ref(),
                )?
            } else {
                (
                    evaluator.evaluate(&map.supercell_cell, &atoms_plus, eq_seed.as_ref())?,
                    None,
                )
            };
            if let Some(clock) = plus_clock {
                displacements_eval_s += clock.elapsed().as_secs_f64();
            }
            if eval_plus.forces_ha_bohr.len() != n_sc {
                return Err(ScfError::InvalidInput(
                    "phonon: +delta force vector length does not match supercell atom count",
                ));
            }
            total_evaluations += 1;
            displacements.push(DisplacementRecord {
                displaced_atom_index: atom_idx,
                axis,
                sign: 1,
                displacement_bohr: delta,
                potential_energy_ha: eval_plus.potential_energy_ha,
                max_force_ha_bohr: max_atomic_force_norm(&eval_plus.forces_ha_bohr),
                scf_iterations: eval_plus.scf_iterations,
                verified: eval_plus.verified,
            });
            if collect_timings {
                displacement_timings.push(DisplacementTimingRecord {
                    displaced_atom_index: atom_idx,
                    axis,
                    sign: 1,
                    scf_iterations: eval_plus.scf_iterations,
                    verified: eval_plus.verified,
                    timings: plus_timings,
                });
            }

            // -delta evaluation (reusing equilibrium seed only)
            let mut atoms_minus = map.supercell_atoms.clone();
            for (pos, &shift) in atoms_minus[atom_idx]
                .fractional_position
                .iter_mut()
                .zip(&frac_shift)
            {
                *pos -= shift;
            }
            let minus_clock = collect_timings.then(Instant::now);
            let (eval_minus, minus_timings) = if collect_timings {
                evaluator.evaluate_with_timings(
                    &map.supercell_cell,
                    &atoms_minus,
                    eq_seed.as_ref(),
                )?
            } else {
                (
                    evaluator.evaluate(&map.supercell_cell, &atoms_minus, eq_seed.as_ref())?,
                    None,
                )
            };
            if let Some(clock) = minus_clock {
                displacements_eval_s += clock.elapsed().as_secs_f64();
            }
            if eval_minus.forces_ha_bohr.len() != n_sc {
                return Err(ScfError::InvalidInput(
                    "phonon: -delta force vector length does not match supercell atom count",
                ));
            }
            total_evaluations += 1;
            displacements.push(DisplacementRecord {
                displaced_atom_index: atom_idx,
                axis,
                sign: -1,
                displacement_bohr: delta,
                potential_energy_ha: eval_minus.potential_energy_ha,
                max_force_ha_bohr: max_atomic_force_norm(&eval_minus.forces_ha_bohr),
                scf_iterations: eval_minus.scf_iterations,
                verified: eval_minus.verified,
            });
            if collect_timings {
                displacement_timings.push(DisplacementTimingRecord {
                    displaced_atom_index: atom_idx,
                    axis,
                    sign: -1,
                    scf_iterations: eval_minus.scf_iterations,
                    verified: eval_minus.verified,
                    timings: minus_timings,
                });
            }

            let fc_row_clock = collect_timings.then(Instant::now);
            let row = 3 * atom_idx + axis;
            for j in 0..n_sc {
                for beta in 0..3 {
                    // Exact sign convention: Phi_{(i,alpha),(j,beta)} = -(F_{j,beta}(+d) - F_{j,beta}(-d)) / (2 delta)
                    let val = -(eval_plus.forces_ha_bohr[j][beta]
                        - eval_minus.forces_ha_bohr[j][beta])
                        * inv_two_delta;
                    if !val.is_finite() {
                        return Err(ScfError::NonFinite);
                    }
                    raw_phi[row][3 * j + beta] = val;
                }
            }
            if let Some(clock) = fc_row_clock {
                force_constants_s += clock.elapsed().as_secs_f64();
            }
        }
    }

    let fc_post_clock = collect_timings.then(Instant::now);
    // Expand reference-cell rows to the full 3*N_sc x 3*N_sc supercell matrix
    // via exact supercell lattice translational invariance:
    // Phi_{(R_I, kappa_I, a), (R_J, kappa_J, b)} = Phi_{(0, kappa_I, a), ((R_J - R_I) mod N, kappa_J, b)}.
    if !displace_all_supercell_atoms && map.supercell_size() > 1 {
        for i_sc in 0..n_sc {
            let meta_i = &map.atom_map[i_sc];
            if meta_i.cell_shift == [0, 0, 0] {
                continue;
            }
            let i_ref = map.reference_atom_indices[meta_i.prim_index];
            for j_sc in 0..n_sc {
                let meta_j = &map.atom_map[j_sc];
                let rel_shift = [
                    meta_j.cell_shift[0] - meta_i.cell_shift[0],
                    meta_j.cell_shift[1] - meta_i.cell_shift[1],
                    meta_j.cell_shift[2] - meta_i.cell_shift[2],
                ];
                let j_rel = map.supercell_index(meta_j.prim_index, rel_shift);
                for a in 0..3 {
                    for b in 0..3 {
                        raw_phi[3 * i_sc + a][3 * j_sc + b] = raw_phi[3 * i_ref + a][3 * j_rel + b];
                    }
                }
            }
        }
    }

    // Always record raw asymmetry and raw ASR residual BEFORE symmetrization/ASR.
    let asymmetry_max_ha_bohr2 = force_constant_asymmetry(&raw_phi);
    let asr_residual_before_ha_bohr2 = asr_residual(&raw_phi);

    let phi_pre_asr = if settings.symmetrize_force_constants {
        symmetrize_force_constants(&raw_phi)
    } else {
        raw_phi.clone()
    };

    let asr_app = apply_asr_detailed(&raw_phi, settings.asr, settings.symmetrize_force_constants)?;
    let asr_phi = asr_app.force_constants_ha_bohr2;
    let asr_iterations = asr_app.iterations;
    let asr_residual_after_ha_bohr2 = asr_app.residual_after_ha_bohr2;
    let asr_asymmetry_after_ha_bohr2 = asr_app.asymmetry_after_ha_bohr2;
    let asr_converged = asr_app.converged;
    if let Some(clock) = fc_post_clock {
        force_constants_s += clock.elapsed().as_secs_f64();
    }

    let dyn_clock = collect_timings.then(Instant::now);
    let mut q_results = Vec::with_capacity(settings.q_points.len());
    for &q in &settings.q_points {
        let d_raw = build_dynamical_matrix(&map, &phi_pre_asr, &prim_masses_me, q)?;
        let raw_modes = diagonalize_dynamical_matrix(&d_raw)?;

        let d_asr = build_dynamical_matrix(&map, &asr_phi, &prim_masses_me, q)?;
        let asr_modes = diagonalize_dynamical_matrix(&d_asr)?;

        q_results.push(QPointPhonons {
            q_fractional: q,
            is_commensurate: is_commensurate_q(q, settings.supercell),
            raw: raw_modes,
            asr: asr_modes,
        });
    }
    let report = total_clock.map(|clock| {
        let dynamical_and_evd_s = dyn_clock.map_or(0.0, |c| c.elapsed().as_secs_f64());
        PhononTimingReport {
            timings: PhononTimings {
                total_s: clock.elapsed().as_secs_f64(),
                supercell_setup_s,
                equilibrium_eval_s,
                displacements_eval_s,
                force_constants_s,
                dynamical_and_evd_s,
            },
            equilibrium: equilibrium_timings,
            displacements: displacement_timings,
        }
    });

    Ok((
        PhononResult {
            settings: settings.clone(),
            supercell_map: map,
            prim_masses_amu,
            prim_masses_me,
            equilibrium_energy_ha,
            equilibrium_max_force_ha_bohr,
            equilibrium_scf_iterations,
            total_evaluations,
            displacements,
            raw_force_constants_ha_bohr2: raw_phi,
            asr_force_constants_ha_bohr2: asr_phi,
            asymmetry_max_ha_bohr2,
            asr_residual_before_ha_bohr2,
            asr_residual_after_ha_bohr2,
            asr_asymmetry_after_ha_bohr2,
            asr_iterations,
            asr_converged,
            q_results,
        },
        report,
    ))
}
