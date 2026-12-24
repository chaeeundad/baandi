//! Ground-state Bloch basis/Hamiltonian preparation and exact `k`-to-`k+q`
//! mapping with reciprocal-lattice Umklapp vector `G_0`.
//!
//! For every ground-state k-point `k` (canonicalized to `[-1/2, 1/2)^3`) and
//! phonon wavevector `q`, we define:
//! - `k' = wrap_fractional(k + q) in [-1/2, 1/2)^3`,
//! - `G_0 = round(k + q - k') in Z^3`,
//!
//! so that `k + q = k' + G_0` identically.
//!
//! States at `k + q` are represented in BAANDI's standard wrapped plane-wave
//! basis `B(k')` (`PlaneWaveBasis::at_k(cell, cutoff, k')`):
//!   `psi_{m,k+q}(r) = Omega^{-1/2} sum_{G' in B(k')} c_{m,k'}(G') exp(i (k' + G') . r)`.
//! In this representation:
//! - `H_{k+q}` is literally BAANDI's `Hamiltonian` built on `B(k')`.
//! - When `k'` matches a ground-state mesh point `k_j`, the occupied subspace
//!   at `k+q` is reused directly from `k_j` without an extra NSCF solve.
//! - When `k'` is not on the ground-state k-mesh, a fixed-density NSCF solve
//!   (or dense EVD on ultra-small bases) supplies the certified occupied bands
//!   at `k'` using the exact converged ground-state density `n_0(r)`.
//! - Multiplying a state `u_{n,k}(r)` by a `q`-modulated local perturbation
//!   `Delta v_q(r) exp(i q.r)` carries the exact Umklapp phase `exp(i G_0.r)`,
//!   and the induced periodic density `Delta n_q(r)` carries the inverse phase
//!   `exp(-i G_0.r)`.

use super::{DfptSettings, K_MATCH_TOLERANCE, sternheimer::OccupiedProjector, validate_dfpt_scope};
use crate::{
    model::{GammaReal, ScfError, ScfOptions, SpeciesPotential, Verification},
    refscf::{
        api::{self, Derivatives, Request},
        nscf,
    },
    refstart::StartInput,
};
use dft_basis::{FftGridSpec, PlaneWaveBasis};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_numerics::{Fft3d, FftPlan3d, linalg::ComplexMatrix};
use dft_physics::{
    data::{Array3, Complex64, Hartree},
    hamiltonian::{Hamiltonian, NonlocalOperator, Species, ionic_local},
    hartree,
};
use dft_solvers::{DenseEigensolver, LinearOperator};

/// Wrap `k + q` into `[-1/2, 1/2)^3` and return `(k_prime, g0_miller)` such that
/// `k_frac + q_frac = k_prime + g0_miller` to machine precision.
pub fn wrap_k_plus_q(k_frac: [f64; 3], q_frac: [f64; 3]) -> Result<([f64; 3], [i32; 3]), ScfError> {
    if k_frac.iter().any(|x| !x.is_finite()) || q_frac.iter().any(|x| !x.is_finite()) {
        return Err(ScfError::NonFinite);
    }
    let raw = [
        k_frac[0] + q_frac[0],
        k_frac[1] + q_frac[1],
        k_frac[2] + q_frac[2],
    ];
    let k_prime = dft_geometry::kpoints::wrap_fractional(raw)
        .map_err(|_| ScfError::InvalidInput("dfpt kmap: invalid fractional k+q"))?;
    let mut g0_miller = [0i32; 3];
    for a in 0..3 {
        let shift = (raw[a] - k_prime[a]).round();
        if !shift.is_finite() || shift < i32::MIN as f64 || shift > i32::MAX as f64 {
            return Err(ScfError::Numerical(
                "dfpt kmap: Umklapp shift G_0 out of i32 range".to_string(),
            ));
        }
        let g0 = shift as i32;
        if (raw[a] - (k_prime[a] + f64::from(g0))).abs() > 1.0e-11 {
            return Err(ScfError::Numerical(format!(
                "dfpt kmap: failed exact k+q = k'+G_0 wrap identity along axis {a}"
            )));
        }
        g0_miller[a] = g0;
    }
    Ok((k_prime, g0_miller))
}

/// Return `true` if two fractional k-points coincide modulo `Z^3` within `K_MATCH_TOLERANCE`.
#[inline]
pub fn fractional_k_matches(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|axis| {
        let d = a[axis] - b[axis];
        (d - d.round()).abs() <= K_MATCH_TOLERANCE
    })
}

/// Converged Bloch eigenpairs and Hamiltonian at a single wrapped reciprocal point `k`.
pub struct BlochKBlock {
    /// Canonical wrapped fractional coordinate and integration weight (weight is 0 for auxiliary `k+q` blocks).
    pub point: KPoint,
    /// Plane-wave basis `B(k)` (`|k + G|^2 / 2 <= E_cut`).
    pub basis: PlaneWaveBasis,
    /// FFT mapping for `B(k)` on the shared ground-state density grid.
    pub grid: FftGridSpec,
    /// Exact ground-state Bloch Hamiltonian `H_k` built from `v_eff(r)` and `NonlocalOperator(k)`.
    pub hamiltonian: Hamiltonian,
    /// Eigenvalues (Hartree), ascending; length `>= n_occ + 1`.
    pub eigenvalues: Vec<f64>,
    /// Orthonormal occupied eigenvectors (`n_pw x n_occ`) in `B(k)` order.
    pub occupied_projector: OccupiedProjector,
    /// Fresh certified `max_{n < n_occ} ||H_k |u_n> - eps_n |u_n>||_2` (Hartree).
    pub max_occ_residual_ha: f64,
    /// Lowest occupied eigenvalue `eps_0` at this k-point (Hartree).
    pub valence_min_ha: f64,
    /// Highest occupied eigenvalue `eps_{n_occ - 1}` at this k-point (Hartree).
    pub valence_max_ha: f64,
    /// Lowest empty eigenvalue `eps_{n_occ}` at this k-point (Hartree).
    pub conduction_min_ha: f64,
}

impl BlochKBlock {
    /// Borrow the `n`-th occupied eigenvector column (`0 <= n < n_occ`).
    #[inline]
    pub fn occupied_column(&self, n: usize) -> &[Complex64] {
        self.occupied_projector.occupied().column(n)
    }
}

/// Ground-state converged DFT state prepared for DFPT linear response across arbitrary `q`.
pub struct GroundStateContext {
    pub cell: Cell,
    pub atoms: Vec<Atom>,
    /// Unwrapped atomic positions (`cell.fractional_to_cartesian_bohr(atom.fractional_position)`)
    /// in Cartesian Bohr, matching input atom order 1:1 with `ewald_dynamical_matrix`,
    /// `dV_loc(q)`, and per-atom `NonlocalOperator::atoms()`.
    pub atom_positions_bohr: Vec<[f64; 3]>,
    /// Index into caller's `potentials` slice for each input atom `kappa`.
    pub atom_species_index: Vec<usize>,
    pub grid_dims: [usize; 3],
    pub density_basis: PlaneWaveBasis,
    pub density_grid: FftGridSpec,
    /// Converged ground-state valence density `n_0(r)` in electrons / Bohr^3.
    pub density: Array3<f64>,
    /// Ground-state effective local potential `V_eff(r) = V_ion(r) + V_H(r) + V_xc(r)` in Hartree.
    pub v_eff: Array3<f64>,
    /// Spatial average `mean(V_eff)` in Hartree (for kinetic diagonal preconditioning).
    pub v_eff_mean: f64,
    /// Number of doubly occupied bands (`N_electrons / 2`).
    pub n_occ: usize,
    /// Ground-state Bloch blocks for the full SCF k-point mesh.
    pub k_blocks: Vec<BlochKBlock>,
    /// Global valence-band maximum across the ground-state k-mesh (Hartree).
    pub global_valence_max_ha: f64,
    /// Global conduction-band minimum across the ground-state k-mesh (Hartree).
    pub global_conduction_min_ha: f64,
    /// Ground-state indirect insulating gap `E_c - E_v` (Hartree).
    pub indirect_gap_ha: f64,
    /// Ground-state total energy (Hartree).
    pub scf_energy_ha: f64,
    /// Ground-state SCF iteration count.
    pub scf_iterations: usize,
}

/// Source of the `k+q` Bloch block for a ground-state k-point `k_index`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KqBlockRef {
    /// Reuses ground-state block `GroundStateContext::k_blocks[gs_index]`.
    GroundState(usize),
    /// Uses an auxiliary NSCF block `KqMapping::extra_blocks[extra_index]`.
    Extra(usize),
}

/// Exact mapping from one ground-state k-point `k` to its `k + q = k' + G_0` partner.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KToKqEntry {
    pub k_index: usize,
    pub k_prime_fractional: [f64; 3],
    pub g0_miller: [i32; 3],
    pub target: KqBlockRef,
}

/// Complete `k`-to-`k+q` mapping and certified Bloch blocks at wavevector `q`.
pub struct KqMapping {
    /// Canonical wrapped fractional wavevector in `[-1/2, 1/2)^3`.
    pub q_fractional: [f64; 3],
    pub entries: Vec<KToKqEntry>,
    pub extra_blocks: Vec<BlochKBlock>,
    /// Minimum indirect gap across both `{k}` and `{k+q}` (Hartree).
    pub combined_indirect_gap_ha: f64,
}

impl KqMapping {
    /// Retrieve the certified Bloch block at `k' = wrap(k + q)` for ground-state index `k_index`.
    #[inline]
    pub fn kq_block<'a>(&'a self, gs: &'a GroundStateContext, k_index: usize) -> &'a BlochKBlock {
        match self.entries[k_index].target {
            KqBlockRef::GroundState(idx) => &gs.k_blocks[idx],
            KqBlockRef::Extra(idx) => &self.extra_blocks[idx],
        }
    }

    /// Number of ground-state k-points that reused an existing SCF k-point block at `k+q`.
    pub fn reused_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| matches!(e.target, KqBlockRef::GroundState(_)))
            .count()
    }
}

/// Build unwrapped Cartesian positions and per-atom species indices in exact
/// 1:1 input atom order (`kappa = 0..atoms.len()`), so that building
/// `NonlocalOperator` and `local_onsite_force_constants` with one `Species`
/// entry per atom guarantees `atom_index == kappa` and consistent C-type phases
/// with `ewald_dynamical_matrix` even when fractional coordinates lie outside `[0, 1)`.
pub(crate) struct AtomGeometry {
    pub atom_positions_bohr: Vec<[f64; 3]>,
    pub atom_species_index: Vec<usize>,
}

pub(crate) fn build_atom_geometry(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
) -> Result<AtomGeometry, ScfError> {
    let mut atom_positions_bohr = Vec::with_capacity(atoms.len());
    let mut atom_species_index = Vec::with_capacity(atoms.len());
    for atom in atoms {
        let idx = potentials
            .iter()
            .position(|p| p.label == atom.species)
            .ok_or(ScfError::InvalidInput("dfpt: unknown atom species"))?;
        if atom.fractional_position.iter().any(|x| !x.is_finite()) {
            return Err(ScfError::NonFinite);
        }
        atom_positions_bohr.push(cell.fractional_to_cartesian_bohr(atom.fractional_position));
        atom_species_index.push(idx);
    }
    Ok(AtomGeometry {
        atom_positions_bohr,
        atom_species_index,
    })
}

/// Build one `Species` entry per input atom so `NonlocalOperator::atoms()` and
/// `dfpt_terms::local_onsite_force_constants` preserve input atom order `0..N` 1:1.
pub(crate) fn per_atom_species<'a>(
    atom_positions_bohr: &'a [[f64; 3]],
    atom_species_index: &[usize],
    potentials: &'a [SpeciesPotential<'a>],
) -> Vec<Species<'a>> {
    atom_positions_bohr
        .iter()
        .zip(atom_species_index)
        .map(|(pos, &sp_idx)| Species {
            potential: potentials[sp_idx].potential,
            positions_bohr: std::slice::from_ref(pos),
        })
        .collect()
}

/// Assemble the exact ground-state effective local potential `V_eff(r) = V_ion + V_H + V_xc`
/// in Hartree on `grid_dims` from a converged ground-state density `n_0(r)`.
pub fn build_effective_local_potential(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    density: &Array3<f64>,
    density_basis: &PlaneWaveBasis,
    density_grid: &FftGridSpec,
) -> Result<Array3<f64>, ScfError> {
    let dims = density_grid.dims();
    if density.shape() != dims {
        return Err(ScfError::InvalidInput(
            "dfpt: density array shape does not match FFT grid",
        ));
    }
    let volume = cell.volume_bohr3();
    let geom = build_atom_geometry(cell, atoms, potentials)?;
    let species = per_atom_species(
        &geom.atom_positions_bohr,
        &geom.atom_species_index,
        potentials,
    );

    let mut fft = FftPlan3d::new(dims)
        .map_err(|e| ScfError::Numerical(format!("dfpt V_eff FFT plan: {e}")))?;

    // 1. Local ionic potential on the density sphere -> real space.
    let v_ion_g = ionic_local(density_basis, volume, &species)?;
    let v_ion_grid_g = density_grid.scatter(&v_ion_g)?;
    let mut v_ion_r = Array3::zeros(dims);
    fft.to_real(&v_ion_grid_g, &mut v_ion_r)
        .map_err(|e| ScfError::Numerical(format!("dfpt V_ion FFT: {e}")))?;
    let scale_ion = v_ion_r.iter().map(|z| z.re.abs()).fold(1.0_f64, f64::max);
    if v_ion_r
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite() || z.im.abs() > 1.0e-10 * scale_ion)
    {
        return Err(ScfError::Numerical(
            "dfpt: local ionic potential has non-negligible imaginary part".to_string(),
        ));
    }

    // 2. Hartree potential (G = 0 explicitly zero).
    let v_h = hartree::evaluate(density, cell, &mut fft)?;

    // 3. LDA XC potential (NLCC is rejected in Phase 1).
    let v_xc = options.functional.evaluate(density, cell, &mut fft)?;

    let mut v_eff = Array3::zeros(dims);
    for (((out, ion), h), &xc) in v_eff
        .iter_mut()
        .zip(&v_ion_r)
        .zip(&v_h.potential)
        .zip(&v_xc.potential)
    {
        let val = ion.re + h.re + xc;
        if !val.is_finite() {
            return Err(ScfError::NonFinite);
        }
        *out = val;
    }
    Ok(v_eff)
}

/// Construct a ground-state `Hamiltonian` at fractional point `k_frac` with the supplied `v_eff`.
#[allow(clippy::too_many_arguments)]
pub fn build_bloch_hamiltonian(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    density_basis: &PlaneWaveBasis,
    grid_dims: [usize; 3],
    v_eff: &Array3<f64>,
    k_frac: [f64; 3],
) -> Result<(PlaneWaveBasis, FftGridSpec, Hamiltonian), ScfError> {
    let basis = PlaneWaveBasis::at_k(cell, Hartree(options.cutoff_hartree), k_frac)?;
    let grid = FftGridSpec::new(&basis, density_basis, Some(grid_dims))?;
    let geom = build_atom_geometry(cell, atoms, potentials)?;
    let species = per_atom_species(
        &geom.atom_positions_bohr,
        &geom.atom_species_index,
        potentials,
    );
    let nonlocal = NonlocalOperator::new_with_rule(
        &basis,
        cell.volume_bohr3(),
        &species,
        options.radial_even_rule,
    )?;
    let hamiltonian = Hamiltonian::new_with_grid(&basis, grid.clone(), v_eff.clone(), nonlocal)?;
    Ok((basis, grid, hamiltonian))
}

/// Freshly compute `max_{n < n_occ} ||H |u_n> - eps_n |u_n>||_2` (Hartree).
fn certify_occupied_residuals(
    hamiltonian: &Hamiltonian,
    occupied: &ComplexMatrix,
    eigenvalues: &[f64],
) -> Result<f64, ScfError> {
    let n_pw = hamiltonian.dimension();
    let n_occ = occupied.cols();
    if occupied.rows() != n_pw || eigenvalues.len() < n_occ {
        return Err(ScfError::InvalidInput(
            "dfpt: eigenvector/eigenvalue shape mismatch during certification",
        ));
    }
    let mut hv = vec![Complex64::default(); n_pw];
    let mut max_res = 0.0_f64;
    for (n, &eps) in eigenvalues.iter().enumerate().take(n_occ) {
        let col = occupied.column(n);
        hamiltonian
            .apply(col, &mut hv)
            .map_err(|e| ScfError::Numerical(format!("dfpt certify H apply: {e}")))?;
        let res_sq: f64 = hv
            .iter()
            .zip(col)
            .map(|(h, c)| (*h - eps * *c).norm_sqr())
            .sum();
        let res = res_sq.sqrt();
        if !res.is_finite() {
            return Err(ScfError::NonFinite);
        }
        max_res = max_res.max(res);
    }
    Ok(max_res)
}

/// Extract the leading `n_occ` columns of a full eigenvector matrix.
fn leading_columns(mat: &ComplexMatrix, cols: usize) -> Result<ComplexMatrix, ScfError> {
    let rows = mat.rows();
    if mat.cols() < cols {
        return Err(ScfError::InvalidInput(
            "dfpt: fewer eigenvector columns than occupied bands",
        ));
    }
    let mut out = ComplexMatrix::zeros(rows, cols)
        .map_err(|e| ScfError::Numerical(format!("dfpt leading_columns: {e}")))?;
    for j in 0..cols {
        out.column_mut(j).copy_from_slice(mat.column(j));
    }
    Ok(out)
}

/// Solve fixed-density eigenpairs at a set of unique fractional k-points using
/// `refscf::nscf::nscf_with` (or `DenseEigensolver` if a tiny toy basis has
/// fewer than `n_occ + 4` plane waves).
#[allow(clippy::too_many_arguments)]
fn solve_fixed_density_blocks(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    density: &Array3<f64>,
    density_basis: &PlaneWaveBasis,
    grid_dims: [usize; 3],
    v_eff: &Array3<f64>,
    n_occ: usize,
    points_with_weights: &[KPoint],
    eigen_tolerance_ha: f64,
) -> Result<Vec<BlochKBlock>, ScfError> {
    if points_with_weights.is_empty() {
        return Ok(Vec::new());
    }
    // Check basis sizes across all requested k-points first.
    let mut built = Vec::with_capacity(points_with_weights.len());
    let mut min_pw = usize::MAX;
    for &pt in points_with_weights {
        let (basis, grid, ham) = build_bloch_hamiltonian(
            cell,
            atoms,
            potentials,
            options,
            density_basis,
            grid_dims,
            v_eff,
            pt.fractional,
        )?;
        min_pw = min_pw.min(basis.vectors().len());
        built.push((pt, basis, grid, ham));
    }
    if min_pw < n_occ + 1 {
        return Err(ScfError::InvalidInput(
            "dfpt: plane-wave basis has no empty bands (need at least n_occ + 1 plane waves)",
        ));
    }

    let nscf_bands = n_occ + 4;
    if min_pw >= nscf_bands {
        // Build normalized weights for `refscf::nscf::nscf_with`.
        let m = points_with_weights.len();
        let mut nscf_points = Vec::with_capacity(m);
        let w = 1.0 / (m as f64);
        let mut acc = 0.0_f64;
        for (i, &pt) in points_with_weights.iter().enumerate() {
            let weight = if i + 1 == m {
                (1.0 - acc).max(w * 0.5)
            } else {
                w
            };
            acc += weight;
            nscf_points.push(KPoint {
                fractional: pt.fractional,
                weight,
            });
        }
        let mut nscf_opts = options.clone();
        nscf_opts.gamma_real = GammaReal::Off;
        nscf_opts.grid_override = Some(grid_dims);
        nscf_opts.bands = Some(nscf_bands);
        let input = StartInput {
            cell,
            atoms,
            potentials,
            options: &nscf_opts,
        };
        let nscf_res = nscf::nscf(
            input,
            std::slice::from_ref(density),
            &nscf_points,
            nscf_bands,
            eigen_tolerance_ha,
        )?;
        let bands_k = &nscf_res.channels[0];
        let mut out = Vec::with_capacity(m);
        for ((pt, basis, grid, ham), b) in built.into_iter().zip(bands_k.iter()) {
            let occ_mat = leading_columns(&b.eigenvectors, n_occ)?;
            let max_res = certify_occupied_residuals(&ham, &occ_mat, &b.eigenvalues)?;
            if max_res > eigen_tolerance_ha * 10.0 {
                return Err(ScfError::Numerical(format!(
                    "dfpt kmap: Hamiltonian residual certification failed ({max_res:e} Ha > {:e} Ha)",
                    eigen_tolerance_ha * 10.0
                )));
            }
            let occupied_projector = OccupiedProjector::new(occ_mat)?;
            let valence_min_ha = b.eigenvalues[0];
            let valence_max_ha = b.eigenvalues[n_occ - 1];
            let conduction_min_ha = b.eigenvalues[n_occ];
            out.push(BlochKBlock {
                point: KPoint {
                    fractional: basis.k_fractional(),
                    weight: pt.weight,
                },
                basis,
                grid,
                hamiltonian: ham,
                eigenvalues: b.eigenvalues.clone(),
                occupied_projector,
                max_occ_residual_ha: max_res,
                valence_min_ha,
                valence_max_ha,
                conduction_min_ha,
            });
        }
        return Ok(out);
    }

    // Ultra-small basis fallback (n_occ + 1 <= n_pw < n_occ + 4): exact dense EVD.
    let mut out = Vec::with_capacity(built.len());
    for (pt, basis, grid, ham) in built {
        let nb = (n_occ + 1).min(basis.vectors().len());
        let sol = DenseEigensolver
            .solve(&ham, nb)
            .map_err(|e| ScfError::Numerical(format!("dfpt dense k-point EVD: {e}")))?;
        let occ_mat = leading_columns(&sol.eigenvectors, n_occ)?;
        let max_res = certify_occupied_residuals(&ham, &occ_mat, &sol.eigenvalues)?;
        let occupied_projector = OccupiedProjector::new(occ_mat)?;
        let valence_min_ha = sol.eigenvalues[0];
        let valence_max_ha = sol.eigenvalues[n_occ - 1];
        let conduction_min_ha = sol.eigenvalues[n_occ];
        out.push(BlochKBlock {
            point: KPoint {
                fractional: basis.k_fractional(),
                weight: pt.weight,
            },
            basis,
            grid,
            hamiltonian: ham,
            eigenvalues: sol.eigenvalues,
            occupied_projector,
            max_occ_residual_ha: max_res,
            valence_min_ha,
            valence_max_ha,
            conduction_min_ha,
        });
    }
    Ok(out)
}

/// Run the converged ground-state SCF and assemble a certified [`GroundStateContext`]
/// ready for DFPT linear response at any set of wavevectors `q`.
pub fn prepare_ground_state(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    k_points: &[KPoint],
    settings: &DfptSettings,
) -> Result<GroundStateContext, ScfError> {
    settings.validate()?;
    validate_dfpt_scope(
        cell,
        atoms,
        potentials,
        options,
        k_points,
        &settings.q_points,
    )?;

    // Determine electron count and ensure at least one empty band (n_occ + 4 for ref SCF).
    let mut electrons = 0.0_f64;
    for atom in atoms {
        let pot = potentials
            .iter()
            .find(|p| p.label == atom.species)
            .ok_or(ScfError::InvalidInput("dfpt: unknown atom species"))?;
        electrons += pot.potential.z_valence();
    }
    let n_occ = electrons.round() as usize / 2;

    let mut scf_opts = options.clone();
    scf_opts.gamma_real = GammaReal::Off;
    if scf_opts.bands.is_some_and(|b| b < n_occ + 1) {
        return Err(ScfError::InvalidInput(
            "dfpt: ScfOptions::bands must include at least one empty band (bands >= n_occ + 1)",
        ));
    }

    let input = StartInput {
        cell,
        atoms,
        potentials,
        options: &scf_opts,
    };
    let mut request = Request::new(settings.scf_profile, k_points.to_vec());
    request.symmetry = None;
    request.derivatives = Derivatives::default();

    let delivered = api::solve(input, request)?;
    let run = delivered.run.into_scalar()?;
    let outcome = &run.outcome;
    let result = &outcome.result;
    let verified = result.verification.as_ref().is_some_and(|v| v.passed());
    if !outcome.converged || (scf_opts.verification == Verification::FixedPoint && !verified) {
        return Err(ScfError::NotConverged {
            history: result.history.clone(),
        });
    }

    let density = result.density.clone();
    let grid_dims = [density.shape()[0], density.shape()[1], density.shape()[2]];
    let density_basis = PlaneWaveBasis::new(cell, Hartree(4.0 * scf_opts.cutoff_hartree))?;
    let density_grid = FftGridSpec::new(&density_basis, &density_basis, Some(grid_dims))?;
    let v_eff = build_effective_local_potential(
        cell,
        atoms,
        potentials,
        &scf_opts,
        &density,
        &density_basis,
        &density_grid,
    )?;
    let v_eff_mean = v_eff.iter().sum::<f64>() / (v_eff.len() as f64);

    // Check if the SCF eigenpairs already meet `ground_state_eigen_tolerance_ha`;
    // otherwise polish all ground-state k-points with fixed-density NSCF on the exact
    // converged ground-state density.
    let mut k_blocks = Vec::with_capacity(result.k_points.len());
    let mut needs_polish = false;
    for k_sol in &result.k_points {
        if k_sol.solution.eigenvalues.len() < n_occ + 1
            || k_sol.solution.residuals[..n_occ]
                .iter()
                .any(|&r| !r.is_finite() || r > settings.ground_state_eigen_tolerance_ha)
        {
            needs_polish = true;
            break;
        }
    }

    if !needs_polish {
        for k_sol in &result.k_points {
            let (basis, grid, ham) = build_bloch_hamiltonian(
                cell,
                atoms,
                potentials,
                &scf_opts,
                &density_basis,
                grid_dims,
                &v_eff,
                k_sol.point.fractional,
            )?;
            let occ_mat = leading_columns(&k_sol.solution.eigenvectors, n_occ)?;
            let max_res = certify_occupied_residuals(&ham, &occ_mat, &k_sol.solution.eigenvalues)?;
            if max_res > settings.ground_state_eigen_tolerance_ha {
                needs_polish = true;
                k_blocks.clear();
                break;
            }
            let occupied_projector = OccupiedProjector::new(occ_mat)?;
            let valence_min_ha = k_sol.solution.eigenvalues[0];
            let valence_max_ha = k_sol.solution.eigenvalues[n_occ - 1];
            let conduction_min_ha = k_sol.solution.eigenvalues[n_occ];
            k_blocks.push(BlochKBlock {
                point: KPoint {
                    fractional: basis.k_fractional(),
                    weight: k_sol.point.weight,
                },
                basis,
                grid,
                hamiltonian: ham,
                eigenvalues: k_sol.solution.eigenvalues.clone(),
                occupied_projector,
                max_occ_residual_ha: max_res,
                valence_min_ha,
                valence_max_ha,
                conduction_min_ha,
            });
        }
    }

    if needs_polish {
        let gs_points: Vec<KPoint> = result.k_points.iter().map(|k| k.point).collect();
        k_blocks = solve_fixed_density_blocks(
            cell,
            atoms,
            potentials,
            &scf_opts,
            &density,
            &density_basis,
            grid_dims,
            &v_eff,
            n_occ,
            &gs_points,
            settings.ground_state_eigen_tolerance_ha,
        )?;
    }

    let global_valence_max_ha = k_blocks
        .iter()
        .map(|b| b.valence_max_ha)
        .fold(f64::NEG_INFINITY, f64::max);
    let global_conduction_min_ha = k_blocks
        .iter()
        .map(|b| b.conduction_min_ha)
        .fold(f64::INFINITY, f64::min);
    let indirect_gap_ha = global_conduction_min_ha - global_valence_max_ha;
    if !indirect_gap_ha.is_finite() || indirect_gap_ha <= settings.min_insulating_gap_ha {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): system is metallic or below min_insulating_gap_ha; only insulators are supported in Phase 1",
        ));
    }

    let geom = build_atom_geometry(cell, atoms, potentials)?;
    Ok(GroundStateContext {
        cell: cell.clone(),
        atoms: atoms.to_vec(),
        atom_positions_bohr: geom.atom_positions_bohr,
        atom_species_index: geom.atom_species_index,
        grid_dims,
        density_basis,
        density_grid,
        density,
        v_eff,
        v_eff_mean,
        n_occ,
        k_blocks,
        global_valence_max_ha,
        global_conduction_min_ha,
        indirect_gap_ha,
        scf_energy_ha: result.total_hartree(),
        scf_iterations: result.history.len(),
    })
}

/// Build the exact `k`-to-`k+q` mapping for wavevector `q_frac`, reusing ground-state
/// SCF k-points whenever `wrap(k + q)` matches an existing mesh point and solving
/// fixed-density NSCF only for unique unmatched `k'` points.
pub fn build_kq_mapping(
    gs: &GroundStateContext,
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    q_frac: [f64; 3],
    eigen_tolerance_ha: f64,
    min_insulating_gap_ha: f64,
) -> Result<KqMapping, ScfError> {
    if q_frac.iter().any(|x| !x.is_finite()) {
        return Err(ScfError::InvalidInput(
            "dfpt kmap: q-point coordinates must be finite",
        ));
    }
    // Canonicalize q to [-1/2, 1/2)^3 FIRST so G_0 = k + q_wrapped - k' matches
    // ResponseWorkspace's q_wrapped = wrap_fractional(q) identically (including at q = +0.5!).
    let q_wrapped = dft_geometry::kpoints::wrap_fractional(q_frac)
        .map_err(|_| ScfError::InvalidInput("dfpt kmap: invalid fractional q"))?;

    let mut entries = Vec::with_capacity(gs.k_blocks.len());
    let mut unique_extra_k: Vec<[f64; 3]> = Vec::new();

    for (k_index, kb) in gs.k_blocks.iter().enumerate() {
        let (k_prime, g0_miller) = wrap_k_plus_q(kb.point.fractional, q_wrapped)?;
        let target = if let Some(gs_idx) = gs
            .k_blocks
            .iter()
            .position(|cand| fractional_k_matches(cand.point.fractional, k_prime))
        {
            KqBlockRef::GroundState(gs_idx)
        } else if let Some(extra_idx) = unique_extra_k
            .iter()
            .position(|&cand| fractional_k_matches(cand, k_prime))
        {
            KqBlockRef::Extra(extra_idx)
        } else {
            let extra_idx = unique_extra_k.len();
            unique_extra_k.push(k_prime);
            KqBlockRef::Extra(extra_idx)
        };
        entries.push(KToKqEntry {
            k_index,
            k_prime_fractional: k_prime,
            g0_miller,
            target,
        });
    }

    let extra_points: Vec<KPoint> = unique_extra_k
        .iter()
        .map(|&fractional| KPoint {
            fractional,
            weight: 0.0,
        })
        .collect();
    let extra_blocks = solve_fixed_density_blocks(
        &gs.cell,
        &gs.atoms,
        potentials,
        options,
        &gs.density,
        &gs.density_basis,
        gs.grid_dims,
        &gs.v_eff,
        gs.n_occ,
        &extra_points,
        eigen_tolerance_ha,
    )?;

    // Verify insulating gap across BOTH {k} and {k+q}.
    let max_v = gs.global_valence_max_ha.max(
        extra_blocks
            .iter()
            .map(|b| b.valence_max_ha)
            .fold(f64::NEG_INFINITY, f64::max),
    );
    let min_c = gs.global_conduction_min_ha.min(
        extra_blocks
            .iter()
            .map(|b| b.conduction_min_ha)
            .fold(f64::INFINITY, f64::min),
    );
    let combined_indirect_gap_ha = min_c - max_v;
    if !combined_indirect_gap_ha.is_finite() || combined_indirect_gap_ha <= min_insulating_gap_ha {
        return Err(ScfError::InvalidInput(
            "dfpt (Phase 1): combined {k, k+q} spectrum violates min_insulating_gap_ha (metallic crossing)",
        ));
    }

    Ok(KqMapping {
        q_fractional: q_wrapped,
        entries,
        extra_blocks,
        combined_indirect_gap_ha,
    })
}
