//! Phase 2b: Two-terminal device junction assembled from a separate supercell
//! `RealSpaceHamiltonian` coupled to semi-infinite bulk leads (issue #222,
//! `docs/research/negf-phase2b-design.md`, ADR 0072 §7).
//!
//! Core fail-closed guarantees:
//! 1. **Explicit orbital partition (`DeviceMapping`):** Five pairwise-disjoint
//!    index lists `[left_outer_pl, left_inner_pl, central_region, right_inner_pl, right_outer_pl]`
//!    whose union covers `0..N_sc` identically.
//! 2. **Optional explicit per-lead unitary gauge (`LeadGauge`):** `Identity` (default)
//!    or validated `Unitary(U_X)` (`||U^H U - I||_F / sqrt(N_X) <= unitary_tol`, never
//!    silently fitted).
//! 3. **Global Frobenius-optimal single-scalar energy alignment (`AlignmentMode`):**
//!    `Delta E_X* = sum_q w_q (1 / N_X) Re Tr(H00^{(sc, out-X)}(k_q) - H00_tilde^{(X)}(k_q))`,
//!    with optional `require_symmetric_shift` fail-closed guard.
//! 4. **Five fail-closed interface checks at EVERY `k_perp`:**
//!    `delta_00`, `delta_01` (along `+a_t`: `<L1|H|L2>` and `<R2|H|R1>`),
//!    `delta_range` (outer-buffer locality in `H_0^{sc}`), `delta_wrap`
//!    (`ZeroAllInterSupercell` vs `CutPeriodicBoundary`), and Hermiticity/unitarity,
//!    all normalized by shift- and scale-invariant lead denominators.
//! 5. **ADR 0017:** Pure numerical core — zero file I/O, serde, or logging.
//!    Phase 1 `crate::greens` and `crate::two_terminal` remain completely unchanged.

use crate::greens::{self, GreensError, adjoint, frobenius};
use crate::principal_layer::{
    BulkTransmissionPoint, DEFAULT_HERMITICITY_TOL, HoppingBlock, KPerpTransmission, PackingPolicy,
    PrincipalLayerError, RealSpaceHamiltonian, TransportAxis, TransverseMesh,
    build_principal_layer, fold_transverse,
};
use crate::two_terminal::{self, Lead, SolverSettings, TransmissionPoint, TwoTerminalSystem};
use faer::Mat;
use num_complex::Complex64 as C64;
use std::collections::BTreeMap;

/// Exact tight-binding interface preset (`negf-phase2b-design.md` §3).
pub const DEFAULT_EXACT_INTERFACE_TOL: f64 = 1e-10;
/// Physical DFT projected-subspace `H00` / `H01` tolerance preset (`§3`).
pub const DEFAULT_DFT_H00_H01_TOL: f64 = 1e-3;
/// Physical DFT projected-subspace outer-range & wrap-around preset (`§3`).
pub const DEFAULT_DFT_WRAP_RANGE_TOL: f64 = 1e-4;

/// How inter-supercell periodic hoppings `R_t^{sc} != 0` are checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WrapAroundPolicy {
    /// Open / isolated supercell along `axis`: ALL `R_t^{sc} != 0` blocks count
    /// toward `delta_wrap` and must satisfy `<= tol_wrap`.
    ZeroAllInterSupercell,
    /// Periodic crystal supercell along `axis` cut at the single nearest-image
    /// boundary bridge `<PL_{R,1} | H(R_t^{sc}=+1) | PL_{L,1}>` and its adjoint
    /// `<PL_{L,1} | H(R_t^{sc}=-1) | PL_{R,1}>`. All other entries of `R_t^{sc} = +-1`
    /// and all `|R_t^{sc}| >= 2` blocks count toward `delta_wrap`.
    CutPeriodicBoundary,
}

/// Optional explicit unitary basis transformation applied to a bulk lead before
/// comparing against the supercell outer buffers (never auto-fitted).
#[derive(Clone, Debug, Default)]
pub enum LeadGauge {
    /// Supercell outer buffers use the identical basis and ordering as the bulk lead.
    #[default]
    Identity,
    /// Explicit unitary matrix `U_X` (`N_X x N_X`) transforming the bulk lead into the
    /// supercell buffer basis: `H_tilde = U_X^H H U_X`.
    Unitary(Mat<C64>),
}

/// Scalar potential alignment policy between bulk leads and the device supercell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AlignmentMode {
    /// Compute one global (`k_perp`-independent) Frobenius-optimal real scalar
    /// shift `Delta E_X*` per lead from the `k_perp`-weighted trace difference.
    AutoScalar {
        /// Optional guard requiring `|Delta E_L* - Delta E_R*| <= tol_sym`.
        require_symmetric_shift: Option<f64>,
    },
    /// Use explicit finite caller-supplied scalar shifts.
    FixedScalar {
        delta_e_left: f64,
        delta_e_right: f64,
    },
}

impl Default for AlignmentMode {
    fn default() -> Self {
        Self::AutoScalar {
            require_symmetric_shift: None,
        }
    }
}

/// Which energy reference the caller's energy grid uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EnergyFrame {
    /// Energies are in the device supercell's own energy frame (matching aligned leads
    /// `H00^{(X)} + Delta E_X I`).
    #[default]
    DeviceSupercell,
    /// Energies are given in the unshifted bulk left-lead frame and shifted internally
    /// by `+Delta E_L` into the device supercell frame.
    LeftLead,
}

/// Fail-closed interface matching tolerances (`negf-phase2b-design.md` §3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterfaceTolerances {
    pub tol_h00: f64,
    pub tol_h01: f64,
    pub tol_range: f64,
    pub tol_wrap: f64,
    pub hermiticity_tol: f64,
    pub unitary_tol: f64,
}

impl Default for InterfaceTolerances {
    fn default() -> Self {
        Self::exact()
    }
}

impl InterfaceTolerances {
    /// Strict preset (`1e-10` interface, `1e-12` Hermiticity/unitarity) for exact TB models.
    pub const fn exact() -> Self {
        Self {
            tol_h00: DEFAULT_EXACT_INTERFACE_TOL,
            tol_h01: DEFAULT_EXACT_INTERFACE_TOL,
            tol_range: DEFAULT_EXACT_INTERFACE_TOL,
            tol_wrap: DEFAULT_EXACT_INTERFACE_TOL,
            hermiticity_tol: DEFAULT_HERMITICITY_TOL,
            unitary_tol: 1e-12,
        }
    }

    /// Physical preset (`1e-3` `H00`/`H01`, `1e-4` range/wrap, `1e-10` Hermiticity) for
    /// real DFT projected-subspace supercells.
    pub const fn dft_default() -> Self {
        Self {
            tol_h00: DEFAULT_DFT_H00_H01_TOL,
            tol_h01: DEFAULT_DFT_H00_H01_TOL,
            tol_range: DEFAULT_DFT_WRAP_RANGE_TOL,
            tol_wrap: DEFAULT_DFT_WRAP_RANGE_TOL,
            hermiticity_tol: 1e-10,
            unitary_tol: 1e-12,
        }
    }

    pub fn validate(&self) -> Result<(), DeviceJunctionError> {
        for (what, val) in [
            ("tol_h00", self.tol_h00),
            ("tol_h01", self.tol_h01),
            ("tol_range", self.tol_range),
            ("tol_wrap", self.tol_wrap),
            ("hermiticity_tol", self.hermiticity_tol),
            ("unitary_tol", self.unitary_tol),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(DeviceJunctionError::InvalidTolerance { what, value: val });
            }
        }
        Ok(())
    }
}

/// Explicit partition of device supercell orbitals `0..N_sc` along `+a_t`:
/// `[left_outer_pl | left_inner_pl | central_region | right_inner_pl | right_outer_pl]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceMapping {
    pub left_outer_pl: Vec<usize>,
    pub left_inner_pl: Vec<usize>,
    pub central_region: Vec<usize>,
    pub right_inner_pl: Vec<usize>,
    pub right_outer_pl: Vec<usize>,
}

impl DeviceMapping {
    /// Standard contiguous supercell ordering:
    /// `0..n_l`, `n_l..2*n_l`, `2*n_l..n_sc-2*n_r`, `n_sc-2*n_r..n_sc-n_r`, `n_sc-n_r..n_sc`.
    pub fn contiguous(
        layer_dim_left: usize,
        layer_dim_right: usize,
        total_device_orbitals: usize,
    ) -> Result<Self, DeviceJunctionError> {
        if layer_dim_left == 0 || layer_dim_right == 0 {
            return Err(DeviceJunctionError::InvalidMapping {
                reason: "lead principal-layer dimensions must be positive",
            });
        }
        let min_req = 2usize
            .saturating_mul(layer_dim_left)
            .saturating_add(2usize.saturating_mul(layer_dim_right));
        if total_device_orbitals < min_req {
            return Err(DeviceJunctionError::InvalidMapping {
                reason: "device supercell has fewer orbitals than 2*N_L + 2*N_R",
            });
        }
        Ok(Self {
            left_outer_pl: (0..layer_dim_left).collect(),
            left_inner_pl: (layer_dim_left..2 * layer_dim_left).collect(),
            central_region: (2 * layer_dim_left..total_device_orbitals - 2 * layer_dim_right)
                .collect(),
            right_inner_pl: (total_device_orbitals - 2 * layer_dim_right
                ..total_device_orbitals - layer_dim_right)
                .collect(),
            right_outer_pl: (total_device_orbitals - layer_dim_right..total_device_orbitals)
                .collect(),
        })
    }

    /// Fail-closed validation: lengths match `N_L` / `N_R`, every index `< device_dim`,
    /// all five slices are pairwise disjoint, and their union covers `0..device_dim`.
    pub fn validate(
        &self,
        layer_dim_left: usize,
        layer_dim_right: usize,
        device_dim: usize,
    ) -> Result<(), DeviceJunctionError> {
        if self.left_outer_pl.len() != layer_dim_left || self.left_inner_pl.len() != layer_dim_left
        {
            return Err(DeviceJunctionError::InvalidMapping {
                reason: "left_outer_pl and left_inner_pl lengths must equal N_L",
            });
        }
        if self.right_inner_pl.len() != layer_dim_right
            || self.right_outer_pl.len() != layer_dim_right
        {
            return Err(DeviceJunctionError::InvalidMapping {
                reason: "right_inner_pl and right_outer_pl lengths must equal N_R",
            });
        }
        let expected_total = 2 * layer_dim_left + self.central_region.len() + 2 * layer_dim_right;
        if expected_total != device_dim {
            return Err(DeviceJunctionError::InvalidMapping {
                reason: "DeviceMapping slices must partition 0..N_sc completely (2*N_L + N_C + 2*N_R == N_sc)",
            });
        }
        let mut seen = vec![false; device_dim];
        for slice in [
            &self.left_outer_pl,
            &self.left_inner_pl,
            &self.central_region,
            &self.right_inner_pl,
            &self.right_outer_pl,
        ] {
            for &idx in slice {
                if idx >= device_dim {
                    return Err(DeviceJunctionError::InvalidMapping {
                        reason: "orbital index out of range of device supercell",
                    });
                }
                if seen[idx] {
                    return Err(DeviceJunctionError::InvalidMapping {
                        reason: "DeviceMapping slices contain duplicate or overlapping orbital indices",
                    });
                }
                seen[idx] = true;
            }
        }
        if !seen.into_iter().all(|v| v) {
            return Err(DeviceJunctionError::InvalidMapping {
                reason: "DeviceMapping does not cover every orbital in 0..N_sc",
            });
        }
        Ok(())
    }
}

/// Typed fail-closed errors for Stage P2b supercell device junction assembly.
#[derive(Clone, Debug, PartialEq)]
pub enum DeviceJunctionError {
    PrincipalLayer(PrincipalLayerError),
    Greens(GreensError),
    InvalidMapping {
        reason: &'static str,
    },
    EnergyUnitMismatch {
        left: String,
        right: String,
        device: String,
    },
    InvalidTolerance {
        what: &'static str,
        value: f64,
    },
    NonUnitaryGauge {
        side: &'static str,
        deviation: f64,
        tolerance: f64,
    },
    AsymmetricPotentialShift {
        delta_e_left: f64,
        delta_e_right: f64,
        diff: f64,
        tolerance: f64,
    },
    OuterH00Mismatch {
        side: &'static str,
        k_perp: [f64; 2],
        defect: f64,
        tolerance: f64,
        delta_e: f64,
    },
    OuterH01Mismatch {
        side: &'static str,
        k_perp: [f64; 2],
        defect: f64,
        tolerance: f64,
    },
    OuterRangeViolation {
        side: &'static str,
        k_perp: [f64; 2],
        defect: f64,
        tolerance: f64,
    },
    WrapAroundExceeded {
        k_perp: [f64; 2],
        defect: f64,
        tolerance: f64,
    },
    EmptyEnergyGrid,
}

impl std::fmt::Display for DeviceJunctionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DeviceJunctionError {}

impl From<PrincipalLayerError> for DeviceJunctionError {
    fn from(value: PrincipalLayerError) -> Self {
        Self::PrincipalLayer(value)
    }
}

impl From<GreensError> for DeviceJunctionError {
    fn from(value: GreensError) -> Self {
        Self::Greens(value)
    }
}

/// Complete specification of a P2b two-terminal supercell junction.
#[derive(Clone, Debug)]
pub struct DeviceJunctionSpec<'a> {
    pub left_lead: &'a RealSpaceHamiltonian,
    pub right_lead: &'a RealSpaceHamiltonian,
    pub device_supercell: &'a RealSpaceHamiltonian,
    pub axis: TransportAxis,
    pub mapping: DeviceMapping,
    pub wrap_policy: WrapAroundPolicy,
    pub left_packing: PackingPolicy,
    pub right_packing: PackingPolicy,
    pub left_gauge: LeadGauge,
    pub right_gauge: LeadGauge,
    pub alignment: AlignmentMode,
    pub tolerances: InterfaceTolerances,
    pub energy_frame: EnergyFrame,
}

/// Aggregated alignment shifts, truncation bounds, and worst interface mismatch residuals across `k_perp`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceAlignmentReport {
    pub delta_e_left: f64,
    pub delta_e_right: f64,
    pub n_pl_left: usize,
    pub n_pl_right: usize,
    pub layer_dim_left: usize,
    pub layer_dim_right: usize,
    pub device_dim: usize,
    pub max_delta_h00_left: f64,
    pub max_delta_h01_left: f64,
    pub max_delta_h00_right: f64,
    pub max_delta_h01_right: f64,
    pub max_delta_range_left: f64,
    pub max_delta_range_right: f64,
    pub max_delta_wrap: f64,
    pub exact_packing_left: bool,
    pub exact_packing_right: bool,
    pub max_dropped_frobenius_left: f64,
    pub max_dropped_spectral_sum_left: f64,
    pub max_dropped_frobenius_right: f64,
    pub max_dropped_spectral_sum_right: f64,
}

/// Verified per-`k_perp` two-terminal system and residuals.
#[derive(Clone, Debug)]
pub struct AlignedDeviceAtK {
    pub k_perp: [f64; 2],
    pub system: TwoTerminalSystem,
    pub delta_e_left: f64,
    pub delta_e_right: f64,
    pub delta_h00_left: f64,
    pub delta_h01_left: f64,
    pub delta_h00_right: f64,
    pub delta_h01_right: f64,
    pub delta_range_left: f64,
    pub delta_range_right: f64,
    pub delta_wrap: f64,
}

/// Complete output of a P2b `k_perp`-averaged two-terminal device transmission run.
#[derive(Clone, Debug)]
pub struct DeviceTransmissionResult {
    pub axis: TransportAxis,
    pub energy_unit: String,
    pub energy_frame: EnergyFrame,
    pub k_mesh: TransverseMesh,
    pub alignment_report: DeviceAlignmentReport,
    pub points: Vec<BulkTransmissionPoint>,
}

fn check_gauge(
    side: &'static str,
    gauge: &LeadGauge,
    expected_dim: usize,
    tol: f64,
) -> Result<(), DeviceJunctionError> {
    let LeadGauge::Unitary(u) = gauge else {
        return Ok(());
    };
    if u.nrows() != expected_dim || u.ncols() != expected_dim {
        return Err(DeviceJunctionError::InvalidMapping {
            reason: "LeadGauge::Unitary matrix dimensions must match lead principal-layer dimension",
        });
    }
    if !greens::is_finite(u) {
        return Err(DeviceJunctionError::NonUnitaryGauge {
            side,
            deviation: f64::NAN,
            tolerance: tol,
        });
    }
    let uh = adjoint(u);
    let id = Mat::<C64>::identity(expected_dim, expected_dim);
    let scale = (expected_dim.max(1) as f64).sqrt();
    let dev = (frobenius(&(&uh * u - &id)) / scale).max(frobenius(&(u * &uh - &id)) / scale);
    if !dev.is_finite() || dev > tol {
        return Err(DeviceJunctionError::NonUnitaryGauge {
            side,
            deviation: dev,
            tolerance: tol,
        });
    }
    Ok(())
}

fn apply_gauge(lead: &Lead, gauge: &LeadGauge) -> Lead {
    match gauge {
        LeadGauge::Identity => lead.clone(),
        LeadGauge::Unitary(u) => {
            let uh = adjoint(u);
            Lead {
                h00: &uh * &lead.h00 * u,
                h01: &uh * &lead.h01 * u,
            }
        }
    }
}

fn extract_subblock(mat: &Mat<C64>, rows: &[usize], cols: &[usize]) -> Mat<C64> {
    Mat::from_fn(rows.len(), cols.len(), |i, j| mat[(rows[i], cols[j])])
}

fn mean_real_trace(a: &Mat<C64>) -> f64 {
    let n = a.nrows().max(1);
    let mut sum = 0.0_f64;
    for i in 0..a.nrows() {
        sum += a[(i, i)].re;
    }
    sum / (n as f64)
}

fn shift_diagonal(h00: &Mat<C64>, delta_e: f64) -> Mat<C64> {
    Mat::from_fn(h00.nrows(), h00.ncols(), |i, j| {
        if i == j {
            h00[(i, j)] + C64::new(delta_e, 0.0)
        } else {
            h00[(i, j)]
        }
    })
}

/// Shift- and scale-invariant denominators for lead `X` at one `k_perp` (`#120` refinement):
/// - `s00 = max(||H00_tilde - mean_diag(H00_tilde) I||_F, ||H01_tilde||_F)` (fallback `1.0`)
/// - `s01 = ||H01_tilde||_F` (fallback `s00` if zero)
fn lead_denominators(lead_rot: &Lead) -> (f64, f64) {
    let mean_d = mean_real_trace(&lead_rot.h00);
    let h00_traceless = shift_diagonal(&lead_rot.h00, -mean_d);
    let n00 = frobenius(&h00_traceless);
    let n01 = frobenius(&lead_rot.h01);
    let s00 = {
        let m = n00.max(n01);
        if m > 0.0 { m } else { 1.0 }
    };
    let s01 = if n01 > 0.0 { n01 } else { s00 };
    (s00, s01)
}

struct PreparedK {
    k_perp: [f64; 2],
    weight: f64,
    lead_l_rot: Lead,
    lead_r_rot: Lead,
    h_dev: Mat<C64>,
    sc_inter_blocks: Vec<(i32, Mat<C64>)>,
}

/// Validate inputs, fold leads and supercell across `k_mesh`, compute global
/// scalar alignments `(Delta E_L, Delta E_R)`, verify all 5 fail-closed gates
/// at every `k_perp`, and assemble verified `TwoTerminalSystem`s.
pub fn assemble_verified_junction(
    spec: &DeviceJunctionSpec<'_>,
    k_mesh: &TransverseMesh,
) -> Result<(DeviceAlignmentReport, Vec<AlignedDeviceAtK>), DeviceJunctionError> {
    spec.tolerances.validate()?;
    k_mesh.validate()?;
    if spec.left_lead.energy_unit != spec.right_lead.energy_unit
        || spec.left_lead.energy_unit != spec.device_supercell.energy_unit
    {
        return Err(DeviceJunctionError::EnergyUnitMismatch {
            left: spec.left_lead.energy_unit.clone(),
            right: spec.right_lead.energy_unit.clone(),
            device: spec.device_supercell.energy_unit.clone(),
        });
    }
    match spec.alignment {
        AlignmentMode::AutoScalar {
            require_symmetric_shift: Some(tol_sym),
        } if !tol_sym.is_finite() || tol_sym < 0.0 => {
            return Err(DeviceJunctionError::InvalidTolerance {
                what: "require_symmetric_shift",
                value: tol_sym,
            });
        }
        AlignmentMode::FixedScalar {
            delta_e_left,
            delta_e_right,
        } if !delta_e_left.is_finite() || !delta_e_right.is_finite() => {
            return Err(DeviceJunctionError::PrincipalLayer(
                PrincipalLayerError::NonFinite {
                    what: "fixed scalar shift",
                    r: None,
                },
            ));
        }
        _ => {}
    }

    let htol = spec.tolerances.hermiticity_tol;
    // Validate all three 3D Hamiltonians up front.
    spec.left_lead.validate(htol)?;
    spec.right_lead.validate(htol)?;
    spec.device_supercell.validate(htol)?;

    // Fold leads and device supercell across all k_perp points.
    let mut prepared = Vec::with_capacity(k_mesh.len());
    let mut n_pl_left = 0usize;
    let mut n_pl_right = 0usize;
    let mut dim_l = 0usize;
    let mut dim_r = 0usize;
    let mut exact_packing_left = true;
    let mut exact_packing_right = true;
    let mut max_dropped_frobenius_left = 0.0_f64;
    let mut max_dropped_spectral_sum_left = 0.0_f64;
    let mut max_dropped_frobenius_right = 0.0_f64;
    let mut max_dropped_spectral_sum_right = 0.0_f64;
    let dev_dim = spec.device_supercell.num_wann;

    for (idx, &(k_perp, weight)) in k_mesh.points.iter().enumerate() {
        let pl_l =
            build_principal_layer(spec.left_lead, spec.axis, k_perp, spec.left_packing, htol)?;
        let pl_r =
            build_principal_layer(spec.right_lead, spec.axis, k_perp, spec.right_packing, htol)?;
        if pl_l.truncation.dropped_shells > 0 {
            exact_packing_left = false;
        }
        if pl_r.truncation.dropped_shells > 0 {
            exact_packing_right = false;
        }
        max_dropped_frobenius_left =
            max_dropped_frobenius_left.max(pl_l.truncation.dropped_frobenius);
        max_dropped_spectral_sum_left =
            max_dropped_spectral_sum_left.max(pl_l.truncation.dropped_spectral_sum);
        max_dropped_frobenius_right =
            max_dropped_frobenius_right.max(pl_r.truncation.dropped_frobenius);
        max_dropped_spectral_sum_right =
            max_dropped_spectral_sum_right.max(pl_r.truncation.dropped_spectral_sum);
        if idx == 0 {
            n_pl_left = pl_l.n_pl;
            n_pl_right = pl_r.n_pl;
            dim_l = pl_l.layer_dim();
            dim_r = pl_r.layer_dim();
            spec.mapping.validate(dim_l, dim_r, dev_dim)?;
            check_gauge("left", &spec.left_gauge, dim_l, spec.tolerances.unitary_tol)?;
            check_gauge(
                "right",
                &spec.right_gauge,
                dim_r,
                spec.tolerances.unitary_tol,
            )?;
        }
        let lead_l_rot = apply_gauge(&pl_l.lead, &spec.left_gauge);
        let lead_r_rot = apply_gauge(&pl_r.lead, &spec.right_gauge);
        let sc_chain = fold_transverse(spec.device_supercell, spec.axis, k_perp, htol)?;
        let h_dev = sc_chain
            .blocks
            .get(&0)
            .cloned()
            .unwrap_or_else(|| Mat::<C64>::zeros(dev_dim, dev_dim));
        let sc_inter_blocks: Vec<(i32, Mat<C64>)> = sc_chain
            .blocks
            .into_iter()
            .filter(|&(rt, _)| rt != 0)
            .collect();
        prepared.push(PreparedK {
            k_perp,
            weight,
            lead_l_rot,
            lead_r_rot,
            h_dev,
            sc_inter_blocks,
        });
    }

    // Global k_perp-independent scalar alignment (Delta E_L, Delta E_R).
    let (delta_e_left, delta_e_right) = match spec.alignment {
        AlignmentMode::FixedScalar {
            delta_e_left,
            delta_e_right,
        } => (delta_e_left, delta_e_right),
        AlignmentMode::AutoScalar {
            require_symmetric_shift,
        } => {
            let mut de_l = 0.0_f64;
            let mut de_r = 0.0_f64;
            for pk in &prepared {
                let h_sc_l00 = extract_subblock(
                    &pk.h_dev,
                    &spec.mapping.left_outer_pl,
                    &spec.mapping.left_outer_pl,
                );
                let h_sc_r00 = extract_subblock(
                    &pk.h_dev,
                    &spec.mapping.right_outer_pl,
                    &spec.mapping.right_outer_pl,
                );
                de_l +=
                    pk.weight * (mean_real_trace(&h_sc_l00) - mean_real_trace(&pk.lead_l_rot.h00));
                de_r +=
                    pk.weight * (mean_real_trace(&h_sc_r00) - mean_real_trace(&pk.lead_r_rot.h00));
            }
            if let Some(tol_sym) = require_symmetric_shift {
                let diff = (de_l - de_r).abs();
                if diff > tol_sym {
                    return Err(DeviceJunctionError::AsymmetricPotentialShift {
                        delta_e_left: de_l,
                        delta_e_right: de_r,
                        diff,
                        tolerance: tol_sym,
                    });
                }
            }
            (de_l, de_r)
        }
    };

    // Precompute buffer membership flags for locality & wrap checks.
    let mut is_l_outer = vec![false; dev_dim];
    let mut is_r_outer = vec![false; dev_dim];
    for &i in &spec.mapping.left_outer_pl {
        is_l_outer[i] = true;
    }
    for &i in &spec.mapping.right_outer_pl {
        is_r_outer[i] = true;
    }
    let mut left_far_cols = Vec::with_capacity(
        spec.mapping.central_region.len()
            + spec.mapping.right_inner_pl.len()
            + spec.mapping.right_outer_pl.len(),
    );
    left_far_cols.extend_from_slice(&spec.mapping.central_region);
    left_far_cols.extend_from_slice(&spec.mapping.right_inner_pl);
    left_far_cols.extend_from_slice(&spec.mapping.right_outer_pl);

    let mut right_far_rows = Vec::with_capacity(
        spec.mapping.left_outer_pl.len()
            + spec.mapping.left_inner_pl.len()
            + spec.mapping.central_region.len(),
    );
    right_far_rows.extend_from_slice(&spec.mapping.left_outer_pl);
    right_far_rows.extend_from_slice(&spec.mapping.left_inner_pl);
    right_far_rows.extend_from_slice(&spec.mapping.central_region);

    let mut max_delta_h00_left = 0.0_f64;
    let mut max_delta_h01_left = 0.0_f64;
    let mut max_delta_h00_right = 0.0_f64;
    let mut max_delta_h01_right = 0.0_f64;
    let mut max_delta_range_left = 0.0_f64;
    let mut max_delta_range_right = 0.0_f64;
    let mut max_delta_wrap = 0.0_f64;

    let mut aligned_all = Vec::with_capacity(prepared.len());
    for pk in prepared {
        let (s00_l, s01_l) = lead_denominators(&pk.lead_l_rot);
        let (s00_r, s01_r) = lead_denominators(&pk.lead_r_rot);

        let lead_l_aligned = Lead {
            h00: shift_diagonal(&pk.lead_l_rot.h00, delta_e_left),
            h01: pk.lead_l_rot.h01.clone(),
        };
        let lead_r_aligned = Lead {
            h00: shift_diagonal(&pk.lead_r_rot.h00, delta_e_right),
            h01: pk.lead_r_rot.h01.clone(),
        };

        // 1. Outer H00 checks (after single global scalar shift Delta E_X).
        let h_sc_l00 = extract_subblock(
            &pk.h_dev,
            &spec.mapping.left_outer_pl,
            &spec.mapping.left_outer_pl,
        );
        let delta_h00_left = frobenius(&(&h_sc_l00 - &lead_l_aligned.h00)) / s00_l;
        if delta_h00_left > spec.tolerances.tol_h00 {
            return Err(DeviceJunctionError::OuterH00Mismatch {
                side: "left",
                k_perp: pk.k_perp,
                defect: delta_h00_left,
                tolerance: spec.tolerances.tol_h00,
                delta_e: delta_e_left,
            });
        }

        let h_sc_r00 = extract_subblock(
            &pk.h_dev,
            &spec.mapping.right_outer_pl,
            &spec.mapping.right_outer_pl,
        );
        let delta_h00_right = frobenius(&(&h_sc_r00 - &lead_r_aligned.h00)) / s00_r;
        if delta_h00_right > spec.tolerances.tol_h00 {
            return Err(DeviceJunctionError::OuterH00Mismatch {
                side: "right",
                k_perp: pk.k_perp,
                defect: delta_h00_right,
                tolerance: spec.tolerances.tol_h00,
                delta_e: delta_e_right,
            });
        }

        // 2. Outer interlayer H01 checks (left -> right along +a_t).
        let h_sc_l01 = extract_subblock(
            &pk.h_dev,
            &spec.mapping.left_outer_pl,
            &spec.mapping.left_inner_pl,
        );
        let delta_h01_left = frobenius(&(&h_sc_l01 - &lead_l_aligned.h01)) / s01_l;
        if delta_h01_left > spec.tolerances.tol_h01 {
            return Err(DeviceJunctionError::OuterH01Mismatch {
                side: "left",
                k_perp: pk.k_perp,
                defect: delta_h01_left,
                tolerance: spec.tolerances.tol_h01,
            });
        }

        let h_sc_r01 = extract_subblock(
            &pk.h_dev,
            &spec.mapping.right_inner_pl,
            &spec.mapping.right_outer_pl,
        );
        let delta_h01_right = frobenius(&(&h_sc_r01 - &lead_r_aligned.h01)) / s01_r;
        if delta_h01_right > spec.tolerances.tol_h01 {
            return Err(DeviceJunctionError::OuterH01Mismatch {
                side: "right",
                k_perp: pk.k_perp,
                defect: delta_h01_right,
                tolerance: spec.tolerances.tol_h01,
            });
        }

        // 3. Outer-layer range locality inside H_0^{sc}(k_perp).
        let h_far_l = extract_subblock(&pk.h_dev, &spec.mapping.left_outer_pl, &left_far_cols);
        let delta_range_left = frobenius(&h_far_l) / s01_l;
        if delta_range_left > spec.tolerances.tol_range {
            return Err(DeviceJunctionError::OuterRangeViolation {
                side: "left",
                k_perp: pk.k_perp,
                defect: delta_range_left,
                tolerance: spec.tolerances.tol_range,
            });
        }

        let h_far_r = extract_subblock(&pk.h_dev, &right_far_rows, &spec.mapping.right_outer_pl);
        let delta_range_right = frobenius(&h_far_r) / s01_r;
        if delta_range_right > spec.tolerances.tol_range {
            return Err(DeviceJunctionError::OuterRangeViolation {
                side: "right",
                k_perp: pk.k_perp,
                defect: delta_range_right,
                tolerance: spec.tolerances.tol_range,
            });
        }

        // 4. Periodic supercell wrap-around isolation across R_t^{sc} != 0.
        let mut wrap_sq = 0.0_f64;
        for (rt, blk) in &pk.sc_inter_blocks {
            match spec.wrap_policy {
                WrapAroundPolicy::ZeroAllInterSupercell => {
                    let nrm = frobenius(blk);
                    wrap_sq += nrm * nrm;
                }
                WrapAroundPolicy::CutPeriodicBoundary => {
                    for j in 0..dev_dim {
                        for i in 0..dev_dim {
                            let is_seam = (*rt == 1 && is_r_outer[i] && is_l_outer[j])
                                || (*rt == -1 && is_l_outer[i] && is_r_outer[j]);
                            if !is_seam {
                                wrap_sq += blk[(i, j)].norm_sqr();
                            }
                        }
                    }
                }
            }
        }
        let s_wrap = s01_l.max(s01_r);
        let delta_wrap = wrap_sq.sqrt() / s_wrap;
        if delta_wrap > spec.tolerances.tol_wrap {
            return Err(DeviceJunctionError::WrapAroundExceeded {
                k_perp: pk.k_perp,
                defect: delta_wrap,
                tolerance: spec.tolerances.tol_wrap,
            });
        }

        max_delta_h00_left = max_delta_h00_left.max(delta_h00_left);
        max_delta_h01_left = max_delta_h01_left.max(delta_h01_left);
        max_delta_h00_right = max_delta_h00_right.max(delta_h00_right);
        max_delta_h01_right = max_delta_h01_right.max(delta_h01_right);
        max_delta_range_left = max_delta_range_left.max(delta_range_left);
        max_delta_range_right = max_delta_range_right.max(delta_range_right);
        max_delta_wrap = max_delta_wrap.max(delta_wrap);

        // 5. Assemble verified Phase 1 TwoTerminalSystem.
        let mut v_left_device = Mat::<C64>::zeros(dim_l, dev_dim);
        for (j, &dev_col) in spec.mapping.left_outer_pl.iter().enumerate() {
            for i in 0..dim_l {
                v_left_device[(i, dev_col)] = lead_l_aligned.h01[(i, j)];
            }
        }
        let mut v_device_right = Mat::<C64>::zeros(dev_dim, dim_r);
        for (i, &dev_row) in spec.mapping.right_outer_pl.iter().enumerate() {
            for j in 0..dim_r {
                v_device_right[(dev_row, j)] = lead_r_aligned.h01[(i, j)];
            }
        }

        let system = TwoTerminalSystem {
            device: pk.h_dev,
            left: lead_l_aligned,
            v_left_device,
            right: lead_r_aligned,
            v_device_right,
            energy_unit: spec.device_supercell.energy_unit.clone(),
        };

        aligned_all.push(AlignedDeviceAtK {
            k_perp: pk.k_perp,
            system,
            delta_e_left,
            delta_e_right,
            delta_h00_left,
            delta_h01_left,
            delta_h00_right,
            delta_h01_right,
            delta_range_left,
            delta_range_right,
            delta_wrap,
        });
    }

    let report = DeviceAlignmentReport {
        delta_e_left,
        delta_e_right,
        n_pl_left,
        n_pl_right,
        layer_dim_left: dim_l,
        layer_dim_right: dim_r,
        device_dim: dev_dim,
        max_delta_h00_left,
        max_delta_h01_left,
        max_delta_h00_right,
        max_delta_h01_right,
        max_delta_range_left,
        max_delta_range_right,
        max_delta_wrap,
        exact_packing_left,
        exact_packing_right,
        max_dropped_frobenius_left,
        max_dropped_spectral_sum_left,
        max_dropped_frobenius_right,
        max_dropped_spectral_sum_right,
    };
    Ok((report, aligned_all))
}

/// Evaluate `k_perp`-averaged zero-bias two-terminal device transmission from
/// separate left-lead, right-lead, and device-supercell `RealSpaceHamiltonian`s.
pub fn device_transmission(
    spec: &DeviceJunctionSpec<'_>,
    k_mesh: &TransverseMesh,
    energies: &[f64],
    solver_settings: &SolverSettings,
) -> Result<DeviceTransmissionResult, DeviceJunctionError> {
    if energies.is_empty() {
        return Err(DeviceJunctionError::EmptyEnergyGrid);
    }
    for &e in energies {
        if !e.is_finite() {
            return Err(DeviceJunctionError::PrincipalLayer(
                PrincipalLayerError::NonFinite {
                    what: "energy",
                    r: None,
                },
            ));
        }
    }

    let (alignment_report, aligned_per_k) = assemble_verified_junction(spec, k_mesh)?;
    let eval_energies: Vec<f64> = match spec.energy_frame {
        EnergyFrame::DeviceSupercell => energies.to_vec(),
        EnergyFrame::LeftLead => energies
            .iter()
            .map(|&e| e + alignment_report.delta_e_left)
            .collect(),
    };

    let mut per_k_series: Vec<Vec<TransmissionPoint>> = Vec::with_capacity(aligned_per_k.len());
    for aligned in &aligned_per_k {
        let pts = two_terminal::transmission(&aligned.system, &eval_energies, solver_settings)?;
        per_k_series.push(pts);
    }

    let mut points = Vec::with_capacity(energies.len());
    for (ie, &reported_energy) in energies.iter().enumerate() {
        let mut t_sum = 0.0_f64;
        let mut t_rev_sum = 0.0_f64;
        let mut max_rev_diff = 0.0_f64;
        let mut max_imag = 0.0_f64;
        let mut max_ward = 0.0_f64;
        let mut min_eig_gamma = f64::INFINITY;
        let mut max_im_tr_g = f64::NEG_INFINITY;
        let mut ch_sum = 0.0_f64;
        let mut unresolved = 0usize;
        let mut per_k = Vec::with_capacity(k_mesh.len());

        for ((k_perp, w), series) in k_mesh.points.iter().zip(&per_k_series) {
            let p = &series[ie];
            t_sum += w * p.transmission;
            t_rev_sum += w * p.transmission_reverse;
            max_rev_diff = max_rev_diff.max((p.transmission - p.transmission_reverse).abs());
            max_imag = max_imag.max(p.transmission_imag.abs());
            if p.transmission > 1e-6 {
                max_ward = max_ward.max(p.ward_relative_error);
            }
            min_eig_gamma = min_eig_gamma
                .min(p.min_eig_gamma_left)
                .min(p.min_eig_gamma_right);
            max_im_tr_g = max_im_tr_g
                .max(p.im_trace_surface_left)
                .max(p.im_trace_surface_right);
            match (p.open_channels_left, p.open_channels_right) {
                (Some(cl), Some(cr)) => {
                    ch_sum += w * (cl.min(cr) as f64);
                }
                _ => {
                    unresolved += 1;
                }
            }
            per_k.push(KPerpTransmission {
                k_perp: *k_perp,
                weight: *w,
                point: p.clone(),
            });
        }

        points.push(BulkTransmissionPoint {
            energy: reported_energy,
            transmission: t_sum,
            transmission_reverse: t_rev_sum,
            max_reverse_diff: max_rev_diff,
            max_transmission_imag: max_imag,
            max_ward_relative_error: max_ward,
            min_eig_gamma,
            max_im_trace_surface: max_im_tr_g,
            mean_open_channels: if unresolved == 0 { Some(ch_sum) } else { None },
            unresolved_k_count: unresolved,
            per_k,
        });
    }

    Ok(DeviceTransmissionResult {
        axis: spec.axis,
        energy_unit: spec.device_supercell.energy_unit.clone(),
        energy_frame: spec.energy_frame,
        k_mesh: k_mesh.clone(),
        alignment_report,
        points,
    })
}

/// Construct an exact pristine `n_supercell_layers`-principal-layer supercell
/// `RealSpaceHamiltonian` from a 3D bulk `RealSpaceHamiltonian`, applying a
/// uniform scalar potential shift `scalar_shift` (`+scalar_shift * I` on `R_sc = 0`).
///
/// Preserves exact transverse displacements `R_perp` and single-application `1/g(R)`
/// weights (storing the physical hoppings with supercell degeneracy `1`).
pub fn build_pristine_supercell(
    bulk_hr: &RealSpaceHamiltonian,
    axis: TransportAxis,
    n_supercell_layers: usize,
    wrap_policy: WrapAroundPolicy,
    scalar_shift: f64,
    hermiticity_tol: f64,
) -> Result<RealSpaceHamiltonian, DeviceJunctionError> {
    if n_supercell_layers < 4 {
        return Err(DeviceJunctionError::InvalidMapping {
            reason: "pristine supercell requires at least 4 principal layers (2 left + 2 right buffer)",
        });
    }
    if !scalar_shift.is_finite() {
        return Err(DeviceJunctionError::PrincipalLayer(
            PrincipalLayerError::NonFinite {
                what: "scalar_shift",
                r: None,
            },
        ));
    }
    let summary = bulk_hr.validate(hermiticity_tol)?;
    let t_idx = axis.index();
    let n_pl = summary.max_abs_r[t_idx].max(1);
    let n_cells =
        n_supercell_layers
            .checked_mul(n_pl)
            .ok_or(DeviceJunctionError::InvalidMapping {
                reason: "supercell cell count overflow",
            })?;
    let n_cells_i32 = i32::try_from(n_cells).map_err(|_| DeviceJunctionError::InvalidMapping {
        reason: "supercell cell count exceeds i32",
    })?;
    let nw = bulk_hr.num_wann;
    let sc_dim = n_cells * nw;

    let mut sc_map: BTreeMap<[i32; 3], Mat<C64>> = BTreeMap::new();
    sc_map.insert([0, 0, 0], Mat::<C64>::zeros(sc_dim, sc_dim));

    for blk in &bulk_hr.blocks {
        let inv_g = 1.0 / (blk.degeneracy as f64);
        let rt = blk.r[t_idx];
        for a in 0..n_cells {
            let target = (a as i32) + rt;
            let r_t_sc = target.div_euclid(n_cells_i32);
            if wrap_policy == WrapAroundPolicy::ZeroAllInterSupercell && r_t_sc != 0 {
                continue;
            }
            let b = target.rem_euclid(n_cells_i32) as usize;
            let mut r_sc = blk.r;
            r_sc[t_idx] = r_t_sc;
            let entry = sc_map
                .entry(r_sc)
                .or_insert_with(|| Mat::<C64>::zeros(sc_dim, sc_dim));
            for j in 0..nw {
                for i in 0..nw {
                    entry[(a * nw + i, b * nw + j)] += blk.matrix[(i, j)] * inv_g;
                }
            }
        }
    }

    if let Some(h0) = sc_map.get_mut(&[0, 0, 0]) {
        for i in 0..sc_dim {
            h0[(i, i)] += C64::new(scalar_shift, 0.0);
        }
    }

    let blocks = sc_map
        .into_iter()
        .map(|(r, matrix)| HoppingBlock {
            r,
            degeneracy: 1,
            matrix,
        })
        .collect();
    let sc_hr = RealSpaceHamiltonian::new(sc_dim, blocks, bulk_hr.energy_unit.clone());
    sc_hr.validate(hermiticity_tol)?;
    Ok(sc_hr)
}
