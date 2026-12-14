//! Clean-room Week-2 KKR input adapter and compatibility preflight (Issue #221, W2-3).
//!
//! Provides:
//! 1. Fixed-width Fortran ASCII stock potential parser (`parse_stock_mt_potential`)
//!    with explicit Ry -> Ha unit conversion and strict NUL-byte hygiene.
//! 2. Explicit `StockSpinProjectionPolicy` (fail-closed default on split `nspin = 2` channels;
//!    zero silent spin averaging).
//! 3. Explicit `RadialResamplingPolicy` (fail-closed default on radius deficit `r_max < R_WS`)
//!    and 4th-order cubic `r * V(r)` log-grid resampling preserving the nuclear `-Z/r` cusp.
//! 4. Clean-room deck preflight parser (`parse_kkr_deck_preflight`) for `i_new` + `position.dat`
//!    reporting structured energy-origin, k-mesh, contour, relativity, XC, and electrostatics
//!    contracts and failing closed whenever any compatibility gap exists.

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use dft_geometry::Cell;
use dft_physics::kkr::conventions::{KkrError, ry_to_ha};
use dft_physics::kkr::scattering::{CommonMuffinTinPotential, CommonPotentialMetadata};
use serde::Serialize;
use thiserror::Error;

use crate::kkr::output::sha256_hex;

const CONCENTRATION_SUM_TOL: f64 = 1e-12;
const ZERO_SPLIT_AUDIT_TOL_HA: f64 = 1e-12;
const GRID_MATCH_TOL: f64 = 1e-10;

/// Typed fail-closed error hierarchy for the clean-room KKR deck and stock potential adapter.
#[derive(Debug, Error)]
pub enum DeckAdapterError {
    #[error("KKR deck adapter invalid format: {0}")]
    InvalidFormat(String),
    #[error(
        "KKR stock potential contains embedded NUL (0x00) byte in numeric/header data at line {line}"
    )]
    EmbeddedNulInNumericData { line: usize },
    #[error(
        "KKR stock potential nspin=2 has split spin channels (max|V_up - V_dn|={max_abs_v_diff_ha:.6e} Ha, max|r*(V_up - V_dn)|={max_abs_rv_diff_ha_bohr:.6e} Ha*Bohr > tol={split_tol_ha:.3e} Ha); refusing silent spin averaging under RejectSplitChannels policy"
    )]
    SplitSpinChannelRejected {
        max_abs_v_diff_ha: f64,
        max_abs_rv_diff_ha_bohr: f64,
        split_tol_ha: f64,
    },
    #[error(
        "KKR stock potential radius deficit rejected: stock r_max={stock_r_max_bohr:.6} Bohr < target R_WS={target_r_ws_bohr:.6} Bohr (tol={tol_bohr:.3e} Bohr); refusing silent extrapolation under RejectRadiusDeficit policy"
    )]
    RadiusDeficitRejected {
        stock_r_max_bohr: f64,
        target_r_ws_bohr: f64,
        tol_bohr: f64,
    },
    #[error("KKR deck adapter invalid policy or target grid: {0}")]
    InvalidPolicy(String),
    #[error("KKR deck has {} blocking compatibility gap(s): {}", .0.len(), format_gaps(.0))]
    UnsupportedDeck(Vec<CompatibilityGap>),
    #[error("KKR potential physics validation error: {0}")]
    Physics(#[from] KkrError),
    #[error("KKR deck adapter I/O error: {0}")]
    Io(String),
}

fn format_gaps(gaps: &[CompatibilityGap]) -> String {
    gaps.iter()
        .map(|g| format!("{:?}", g.code))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Core-state descriptor parsed from a stock ASCII potential file (converted to Hartree).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StockCoreState {
    pub n: usize,
    pub l: usize,
    pub kappa: isize,
    pub eigenvalue_ha: f64,
    pub label: String,
}

/// Single spin channel parsed from a fixed-width Fortran ASCII `*_mt_v` stock potential.
///
/// All energies are converted explicitly from Rydberg to Hartree (`1 Ry = 0.5 Ha`) at parse time.
#[derive(Clone, Debug, PartialEq)]
pub struct StockSpinChannel {
    pub title: String,
    pub z_atom: f64,
    pub a_hdr_bohr: f64,
    pub e_fermi_ha: f64,
    pub x_start: f64,
    pub x_end: f64,
    pub h_log: f64,
    pub jmt: usize,
    pub jws: usize,
    pub r_mt_bohr: f64,
    /// Log radial mesh `r(j) = exp(x_start + j * h_log)` in Bohr (`len == jmt`).
    pub r_bohr: Vec<f64>,
    /// `r * V_total(r)` in `Ha * Bohr` (nuclear `-Z` included; `len == jmt`).
    pub r_times_v_ha: Vec<f64>,
    /// Total spherical potential `V_total(r)` in Hartree (`len == jmt`).
    pub v_total_ha: Vec<f64>,
    /// Muffin-tin zero in Hartree.
    pub v_mtz_ha: f64,
    /// Extrapolated nuclear cusp `lim_{r -> 0+} r * V_total_Ha(r)` in `Ha * Bohr`.
    pub measured_cusp_ha_bohr: f64,
    /// Per-spin total radial density `4 * pi * r^2 * rho_s(r)` (`electrons / Bohr`).
    pub rho1_total_4pir2: Vec<f64>,
    /// Declared `rho2` radial point count (`0` when lawfully omitted, otherwise `>= jmt`).
    pub n_rho2: usize,
    /// True iff `n_rho2 > 0` and a tabulated `rho2` block was present in the source file.
    pub rho2_present: bool,
    /// Per-spin core radial density `4 * pi * r^2 * rho_core_s(r)` (`electrons / Bohr`);
    /// empty (`len == 0`) when `n_rho2 == 0` (never fabricated).
    pub rho2_core_4pir2: Vec<f64>,
    /// Tabulated core-state descriptors for this spin channel.
    pub core_states: Vec<StockCoreState>,
}

/// Parsed stock ASCII muffin-tin potential (`nspin = 1` or `2`) with NUL-hygiene audit metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct StockMtPotential {
    pub sha256: String,
    pub banner: String,
    pub nspin: usize,
    pub vdif_ha: f64,
    /// Count of trailing `\x00` padding bytes sanitized exclusively from core-state label suffixes.
    pub sanitized_label_nul_bytes: usize,
    pub channels: Vec<StockSpinChannel>,
}

/// Explicit policy for projecting an `nspin = 2` stock potential onto a nonmagnetic calculation.
///
/// Default is [`Self::RejectSplitChannels`] so split ferromagnetic stock potentials are NEVER
/// silently averaged.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum StockSpinProjectionPolicy {
    /// Default fail-closed policy: reject if `max |V_up(r) - V_dn(r)| > split_tol_ha`.
    RejectSplitChannels { split_tol_ha: f64 },
    /// Explicit opt-in: average `0.5 * (V_up + V_dn)` and sum spin densities `rho_up + rho_dn`.
    ExplicitUnpolarizedAverage,
    /// Explicit opt-in: select spin-up (`channel[0]`) potential and double its spin density.
    SelectSpinUp,
    /// Explicit opt-in: select spin-down (`channel[1]`) potential and double its spin density.
    SelectSpinDown,
}

impl Default for StockSpinProjectionPolicy {
    fn default() -> Self {
        Self::RejectSplitChannels {
            split_tol_ha: ZERO_SPLIT_AUDIT_TOL_HA,
        }
    }
}

/// Machine-readable provenance audit of stock spin projection.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SpinProjectionAudit {
    pub source_sha256: String,
    pub source_nspin: usize,
    pub sanitized_label_nul_bytes: usize,
    pub policy_applied: StockSpinProjectionPolicy,
    pub max_abs_v_diff_ha: f64,
    pub max_abs_rv_diff_ha_bohr: f64,
    pub max_abs_rho_diff: f64,
    pub zero_split: bool,
    /// Declared `rho2` radial point count (`0` when lawfully omitted, otherwise `>= jmt`).
    pub n_rho2: usize,
    /// True iff `n_rho2 > 0` and a tabulated `rho2` block was present in the source file.
    pub rho2_present: bool,
}

/// Nonmagnetic radial potential & densities produced after applying [`StockSpinProjectionPolicy`].
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedNonmagneticPotential {
    pub z_atom: f64,
    pub e_fermi_ha: f64,
    pub x_start: f64,
    pub x_end: f64,
    pub h_log: f64,
    pub r_mt_bohr: f64,
    pub v_mtz_ha: f64,
    pub r_bohr: Vec<f64>,
    pub r_times_v_ha: Vec<f64>,
    pub v_total_ha: Vec<f64>,
    /// Spin-summed total radial density `4 * pi * r^2 * n_tot(r)` on `r_bohr` (`len == r_bohr.len()`).
    pub rho_total_4pir2: Vec<f64>,
    /// Declared `rho2` radial point count from the source potential (`0` when lawfully omitted).
    pub n_rho2: usize,
    /// True iff a tabulated `rho2` block was present in the source potential (`n_rho2 > 0`).
    pub rho2_present: bool,
    /// Spin-summed core radial density `4 * pi * r^2 * n_core(r)` on `r_bohr` (`len == r_bohr.len()`
    /// when `rho2_present`, empty `Vec::new()` when `n_rho2 == 0` — never fabricated).
    pub rho_core_4pir2: Vec<f64>,
    pub audit: SpinProjectionAudit,
}

/// Explicit policy for resampling a stock radial potential onto a target ASA sphere radius `R_WS`.
///
/// Default is [`Self::RejectRadiusDeficit`] so stock potentials ending inside `R_WS` are NEVER
/// silently extrapolated.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(tag = "policy", rename_all = "snake_case")]
pub enum RadialResamplingPolicy {
    /// Default fail-closed policy: reject whenever `stock_r_max_bohr < target_r_ws_bohr - tol_bohr`.
    RejectRadiusDeficit { tol_bohr: f64 },
    /// Explicit opt-in: extend `V_rel(r) = V_rel(r_max)` continuously beyond `stock_r_max_bohr`
    /// to `target_r_ws_bohr` (and zero core density tail beyond `stock_r_max_bohr`).
    ExplicitConstantBoundaryExtension,
}

impl Default for RadialResamplingPolicy {
    fn default() -> Self {
        Self::RejectRadiusDeficit { tol_bohr: 1e-9 }
    }
}

/// Machine-readable provenance audit of log-grid radial resampling and boundary extension.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RadialResamplingAudit {
    pub policy_applied: RadialResamplingPolicy,
    pub source_n_points: usize,
    pub target_n_points: usize,
    pub stock_r_max_bohr: f64,
    pub target_r_ws_bohr: f64,
    pub radius_deficit_bohr: f64,
    pub extended_points: usize,
    pub extrapolation_applied: bool,
    pub interpolation_order: &'static str,
    pub preserved_cusp_ha_bohr: f64,
}

/// Resampled radial potential & densities on the target log grid ending at `target_r_ws_bohr`.
#[derive(Clone, Debug, PartialEq)]
pub struct ResampledRadialPotential {
    pub z_atom: f64,
    pub e_fermi_ha: f64,
    pub v_mtz_ha: f64,
    pub r_ws_bohr: f64,
    pub x_start: f64,
    pub x_end: f64,
    pub h_log: f64,
    pub r_bohr: Vec<f64>,
    pub r_times_v_ha: Vec<f64>,
    pub v_total_ha: Vec<f64>,
    /// Spherical total electron density `n_tot(r) = rho_total_4pir2 / (4 pi r^2)` in `Bohr^-3`.
    pub n_total_r: Vec<f64>,
    /// Declared `rho2` radial point count from the source potential (`0` when lawfully omitted).
    pub n_rho2: usize,
    /// True iff a tabulated `rho2` block was present in the source potential (`n_rho2 > 0`).
    pub rho2_present: bool,
    /// Spherical core electron density `n_core(r) = rho_core_4pir2 / (4 pi r^2)` in `Bohr^-3`
    /// (`len == r_bohr.len()` when `rho2_present`, empty `Vec::new()` when `n_rho2 == 0` — never fabricated).
    pub n_core_r: Vec<f64>,
    pub spin_audit: SpinProjectionAudit,
    pub resampling_audit: RadialResamplingAudit,
}

impl ResampledRadialPotential {
    /// Convert into a validated BAANDI Pathway A [`CommonMuffinTinPotential`] at `lmax`.
    pub fn to_common_muffin_tin(
        &self,
        lmax: usize,
    ) -> Result<CommonMuffinTinPotential, DeckAdapterError> {
        let meta = CommonPotentialMetadata::new(
            self.z_atom,
            self.r_ws_bohr,
            self.v_mtz_ha,
            Some(self.e_fermi_ha),
            lmax,
        )?;
        Ok(CommonMuffinTinPotential::from_r_times_v_ha(
            self.r_bohr.clone(),
            self.r_times_v_ha.clone(),
            meta,
        )?)
    }
}

/// Parse a stock fixed-width Fortran ASCII muffin-tin potential from raw bytes.
///
/// Enforces strict NUL hygiene: trailing `\x00` bytes are permitted ONLY on non-numeric
/// core-state label suffixes (and counted in `sanitized_label_nul_bytes`); ANY `\x00`
/// byte inside numeric/header lines fails closed with [`DeckAdapterError::EmbeddedNulInNumericData`].
pub fn parse_stock_mt_potential(raw_bytes: &[u8]) -> Result<StockMtPotential, DeckAdapterError> {
    let sha256 = sha256_hex(raw_bytes);
    let lines: Vec<&[u8]> = raw_bytes
        .split(|&b| b == b'\n')
        .map(|l| l.strip_suffix(b"\r").unwrap_or(l))
        .collect();

    let mut cursor = 0usize;
    let mut sanitized_label_nul_bytes = 0usize;

    let banner = read_clean_line(&lines, &mut cursor, "file banner")?;
    let header_line = read_clean_line(&lines, &mut cursor, "nspin/vdif header")?;
    let header_tokens: Vec<&str> = header_line.split_whitespace().collect();
    if header_tokens.len() < 2 {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "line {cursor}: expected 'nspin vdif', got '{header_line}'"
        )));
    }
    let nspin: usize = header_tokens[0].parse().map_err(|_| {
        DeckAdapterError::InvalidFormat(format!(
            "line {cursor}: invalid nspin '{}'",
            header_tokens[0]
        ))
    })?;
    if nspin != 1 && nspin != 2 {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "line {cursor}: unsupported nspin={nspin} (expected 1 or 2)"
        )));
    }
    let vdif_ry = parse_fortran_f64(header_tokens[1], cursor, "vdif")?;
    let vdif_ha = ry_to_ha(vdif_ry);

    let mut channels = Vec::with_capacity(nspin);
    for ch_idx in 0..nspin {
        let title = read_clean_line(&lines, &mut cursor, "channel title")?
            .trim()
            .to_string();

        // Line: z_atom a_hdr [extra] e_fermi_ry
        let meta_line = read_clean_line(&lines, &mut cursor, "channel z/a/ef metadata")?;
        let meta_nums = parse_fortran_floats_from_line(&meta_line, cursor)?;
        if meta_nums.len() < 3 {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: channel {ch_idx} metadata expected >= 3 numbers (z, a, ..., ef), got {}",
                meta_nums.len()
            )));
        }
        let z_atom = meta_nums[0];
        let a_hdr_bohr = meta_nums[1];
        let e_fermi_ha = ry_to_ha(*meta_nums.last().expect("len >= 3"));
        if !z_atom.is_finite() || z_atom < 0.0 {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: invalid z_atom={z_atom}"
            )));
        }

        // Line: x_start x_end jmt [jws]
        let grid_line = read_clean_line(&lines, &mut cursor, "radial log-grid header")?;
        let grid_tokens: Vec<&str> = grid_line.split_whitespace().collect();
        if grid_tokens.len() < 3 {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: expected 'x_start x_end jmt [jws]', got '{grid_line}'"
            )));
        }
        let x_start = parse_fortran_f64(grid_tokens[0], cursor, "x_start")?;
        let x_end = parse_fortran_f64(grid_tokens[1], cursor, "x_end")?;
        let jmt: usize = grid_tokens[2].parse().map_err(|_| {
            DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: invalid jmt '{}'",
                grid_tokens[2]
            ))
        })?;
        let jws: usize = if grid_tokens.len() >= 4 {
            grid_tokens[3].parse().map_err(|_| {
                DeckAdapterError::InvalidFormat(format!(
                    "line {cursor}: invalid jws '{}'",
                    grid_tokens[3]
                ))
            })?
        } else {
            jmt
        };
        if jmt < 4 || x_end <= x_start {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: invalid log grid jmt={jmt}, x_start={x_start}, x_end={x_end}"
            )));
        }

        let h_log = (x_end - x_start) / ((jmt - 1) as f64);
        let r_mt_bohr = x_end.exp();
        let mut r_bohr = Vec::with_capacity(jmt);
        for j in 0..jmt {
            if j + 1 == jmt {
                r_bohr.push(r_mt_bohr);
            } else {
                r_bohr.push((x_start + (j as f64) * h_log).exp());
            }
        }

        // Potential block: jmt values of r * V(r) in Ry * Bohr.
        let r_times_v_ry = read_fortran_float_block(&lines, &mut cursor, jmt, "r*V potential")?;
        let r_times_v_ha: Vec<f64> = r_times_v_ry.iter().map(|&rv| ry_to_ha(rv)).collect();
        let v_total_ha: Vec<f64> = r_bohr
            .iter()
            .zip(r_times_v_ha.iter())
            .map(|(&r, &rv)| rv / r)
            .collect();
        let measured_cusp_ha_bohr =
            (r_bohr[1] * r_times_v_ha[0] - r_bohr[0] * r_times_v_ha[1]) / (r_bohr[1] - r_bohr[0]);

        // Muffin-tin zero line: `<v_mtz_ry> [muffin-tin zero]`
        let mtz_line = read_clean_line(&lines, &mut cursor, "muffin-tin zero")?;
        let mtz_tok = mtz_line.split_whitespace().next().ok_or_else(|| {
            DeckAdapterError::InvalidFormat(format!("line {cursor}: empty muffin-tin zero line"))
        })?;
        let v_mtz_ha = ry_to_ha(parse_fortran_f64(mtz_tok, cursor, "v_mtz_ry")?);

        // Total density block header: `n_rho1 ...`
        let rho1_hdr = read_clean_line(&lines, &mut cursor, "rho1 header")?;
        let n_rho1: usize = rho1_hdr
            .split_whitespace()
            .next()
            .ok_or_else(|| {
                DeckAdapterError::InvalidFormat(format!("line {cursor}: empty rho1 header"))
            })?
            .parse()
            .map_err(|_| {
                DeckAdapterError::InvalidFormat(format!(
                    "line {cursor}: invalid n_rho1 in '{rho1_hdr}'"
                ))
            })?;
        if n_rho1 < jmt {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: n_rho1={n_rho1} < jmt={jmt}"
            )));
        }
        let rho1_total_4pir2 =
            read_fortran_float_block(&lines, &mut cursor, n_rho1, "rho1 total density")?;

        // Core header: `n_core_states n_rho2`
        let core_hdr = read_clean_line(&lines, &mut cursor, "core state count header")?;
        let core_hdr_tokens: Vec<&str> = core_hdr.split_whitespace().collect();
        if core_hdr_tokens.len() < 2 {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: expected 'n_core_states n_rho2', got '{core_hdr}'"
            )));
        }
        let n_core_states: usize = core_hdr_tokens[0].parse().map_err(|_| {
            DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: invalid n_core_states '{}'",
                core_hdr_tokens[0]
            ))
        })?;
        let n_rho2: usize = core_hdr_tokens[1].parse().map_err(|_| {
            DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: invalid n_rho2 '{}'",
                core_hdr_tokens[1]
            ))
        })?;
        if n_rho2 != 0 && n_rho2 < jmt {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: n_rho2={n_rho2} must be 0 or >= jmt={jmt}"
            )));
        }

        // Core state descriptor lines (ONLY place trailing \x00 label padding is permitted!).
        let mut core_states = Vec::with_capacity(n_core_states);
        for _ in 0..n_core_states {
            let (state, nuls) = read_core_state_line(&lines, &mut cursor)?;
            sanitized_label_nul_bytes += nuls;
            core_states.push(state);
        }

        let rho2_present = n_rho2 > 0;
        let rho2_core_4pir2 = if rho2_present {
            read_fortran_float_block(&lines, &mut cursor, n_rho2, "rho2 core density")?
        } else {
            Vec::new()
        };

        channels.push(StockSpinChannel {
            title,
            z_atom,
            a_hdr_bohr,
            e_fermi_ha,
            x_start,
            x_end,
            h_log,
            jmt,
            jws,
            r_mt_bohr,
            r_bohr,
            r_times_v_ha,
            v_total_ha,
            v_mtz_ha,
            measured_cusp_ha_bohr,
            rho1_total_4pir2,
            n_rho2,
            rho2_present,
            rho2_core_4pir2,
            core_states,
        });
    }

    // Strict EOF check: reject any unexpected non-blank trailing data (or embedded NUL)
    // after the channel block(s), ensuring lawful `n_rho2 == 0` cannot mask trailing garbage.
    while cursor < lines.len() {
        let trailing = read_clean_line(&lines, &mut cursor, "trailing data")?;
        if !trailing.trim().is_empty() {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {cursor}: unexpected trailing non-blank data after {nspin} spin channel(s)"
            )));
        }
    }

    Ok(StockMtPotential {
        sha256,
        banner: banner.trim().to_string(),
        nspin,
        vdif_ha,
        sanitized_label_nul_bytes,
        channels,
    })
}

/// Load and parse a stock ASCII potential file from disk.
pub fn parse_stock_mt_potential_file(path: &Path) -> Result<StockMtPotential, DeckAdapterError> {
    let bytes = fs::read(path).map_err(|e| {
        DeckAdapterError::Io(format!(
            "failed to read stock potential '{}': {e}",
            path.display()
        ))
    })?;
    parse_stock_mt_potential(&bytes)
}

/// Project a parsed [`StockMtPotential`] onto a nonmagnetic channel using an explicit
/// [`StockSpinProjectionPolicy`]. Never silently averages split channels!
pub fn project_stock_potential_nonmagnetic(
    stock: &StockMtPotential,
    policy: StockSpinProjectionPolicy,
) -> Result<ProjectedNonmagneticPotential, DeckAdapterError> {
    if let StockSpinProjectionPolicy::RejectSplitChannels { split_tol_ha } = policy
        && (!split_tol_ha.is_finite() || split_tol_ha < 0.0)
    {
        return Err(DeckAdapterError::InvalidPolicy(format!(
            "split_tol_ha must be finite and >= 0, got {split_tol_ha}"
        )));
    }
    if stock.channels.is_empty() {
        return Err(DeckAdapterError::InvalidFormat(
            "stock potential contains zero spin channels".into(),
        ));
    }

    if stock.nspin == 1 {
        let ch = &stock.channels[0];
        let jmt = ch.jmt;
        let rho_core_4pir2 = if ch.rho2_present {
            ch.rho2_core_4pir2[..jmt].to_vec()
        } else {
            Vec::new()
        };
        return Ok(ProjectedNonmagneticPotential {
            z_atom: ch.z_atom,
            e_fermi_ha: ch.e_fermi_ha,
            x_start: ch.x_start,
            x_end: ch.x_end,
            h_log: ch.h_log,
            r_mt_bohr: ch.r_mt_bohr,
            v_mtz_ha: ch.v_mtz_ha,
            r_bohr: ch.r_bohr.clone(),
            r_times_v_ha: ch.r_times_v_ha.clone(),
            v_total_ha: ch.v_total_ha.clone(),
            rho_total_4pir2: ch.rho1_total_4pir2[..jmt].to_vec(),
            n_rho2: ch.n_rho2,
            rho2_present: ch.rho2_present,
            rho_core_4pir2,
            audit: SpinProjectionAudit {
                source_sha256: stock.sha256.clone(),
                source_nspin: stock.nspin,
                sanitized_label_nul_bytes: stock.sanitized_label_nul_bytes,
                policy_applied: policy,
                max_abs_v_diff_ha: 0.0,
                max_abs_rv_diff_ha_bohr: 0.0,
                max_abs_rho_diff: 0.0,
                zero_split: true,
                n_rho2: ch.n_rho2,
                rho2_present: ch.rho2_present,
            },
        });
    }

    let up = &stock.channels[0];
    let dn = &stock.channels[1];
    if up.jmt != dn.jmt
        || up.n_rho2 != dn.n_rho2
        || (up.x_start - dn.x_start).abs() > GRID_MATCH_TOL
        || (up.x_end - dn.x_end).abs() > GRID_MATCH_TOL
        || (up.z_atom - dn.z_atom).abs() > GRID_MATCH_TOL
    {
        return Err(DeckAdapterError::InvalidFormat(
            "nspin=2 spin-up and spin-down channels have mismatched radial grids, n_rho2, or Z"
                .into(),
        ));
    }

    let jmt = up.jmt;
    let n_rho2 = up.n_rho2;
    let rho2_present = up.rho2_present;
    let mut max_abs_v_diff_ha = 0.0_f64;
    let mut max_abs_rv_diff_ha_bohr = 0.0_f64;
    let mut max_abs_rho_diff = 0.0_f64;
    for j in 0..jmt {
        max_abs_v_diff_ha = max_abs_v_diff_ha.max((up.v_total_ha[j] - dn.v_total_ha[j]).abs());
        max_abs_rv_diff_ha_bohr =
            max_abs_rv_diff_ha_bohr.max((up.r_times_v_ha[j] - dn.r_times_v_ha[j]).abs());
        max_abs_rho_diff =
            max_abs_rho_diff.max((up.rho1_total_4pir2[j] - dn.rho1_total_4pir2[j]).abs());
    }

    let zero_split = max_abs_v_diff_ha <= ZERO_SPLIT_AUDIT_TOL_HA;

    let (r_times_v_ha, v_total_ha, v_mtz_ha, e_fermi_ha, rho_total_4pir2, rho_core_4pir2) =
        match policy {
            StockSpinProjectionPolicy::RejectSplitChannels { split_tol_ha } => {
                if max_abs_v_diff_ha > split_tol_ha {
                    return Err(DeckAdapterError::SplitSpinChannelRejected {
                        max_abs_v_diff_ha,
                        max_abs_rv_diff_ha_bohr,
                        split_tol_ha,
                    });
                }
                let rho_tot: Vec<f64> = (0..jmt)
                    .map(|j| up.rho1_total_4pir2[j] + dn.rho1_total_4pir2[j])
                    .collect();
                let rho_core: Vec<f64> = if rho2_present {
                    (0..jmt)
                        .map(|j| up.rho2_core_4pir2[j] + dn.rho2_core_4pir2[j])
                        .collect()
                } else {
                    Vec::new()
                };
                (
                    up.r_times_v_ha.clone(),
                    up.v_total_ha.clone(),
                    up.v_mtz_ha,
                    up.e_fermi_ha,
                    rho_tot,
                    rho_core,
                )
            }
            StockSpinProjectionPolicy::ExplicitUnpolarizedAverage => {
                let rv: Vec<f64> = (0..jmt)
                    .map(|j| 0.5 * (up.r_times_v_ha[j] + dn.r_times_v_ha[j]))
                    .collect();
                let v: Vec<f64> = up
                    .r_bohr
                    .iter()
                    .zip(rv.iter())
                    .map(|(&r, &rv_j)| rv_j / r)
                    .collect();
                let rho_tot: Vec<f64> = (0..jmt)
                    .map(|j| up.rho1_total_4pir2[j] + dn.rho1_total_4pir2[j])
                    .collect();
                let rho_core: Vec<f64> = if rho2_present {
                    (0..jmt)
                        .map(|j| up.rho2_core_4pir2[j] + dn.rho2_core_4pir2[j])
                        .collect()
                } else {
                    Vec::new()
                };
                (
                    rv,
                    v,
                    0.5 * (up.v_mtz_ha + dn.v_mtz_ha),
                    0.5 * (up.e_fermi_ha + dn.e_fermi_ha),
                    rho_tot,
                    rho_core,
                )
            }
            StockSpinProjectionPolicy::SelectSpinUp => (
                up.r_times_v_ha.clone(),
                up.v_total_ha.clone(),
                up.v_mtz_ha,
                up.e_fermi_ha,
                up.rho1_total_4pir2[..jmt]
                    .iter()
                    .map(|&v| 2.0 * v)
                    .collect(),
                if rho2_present {
                    up.rho2_core_4pir2[..jmt].iter().map(|&v| 2.0 * v).collect()
                } else {
                    Vec::new()
                },
            ),
            StockSpinProjectionPolicy::SelectSpinDown => (
                dn.r_times_v_ha.clone(),
                dn.v_total_ha.clone(),
                dn.v_mtz_ha,
                dn.e_fermi_ha,
                dn.rho1_total_4pir2[..jmt]
                    .iter()
                    .map(|&v| 2.0 * v)
                    .collect(),
                if rho2_present {
                    dn.rho2_core_4pir2[..jmt].iter().map(|&v| 2.0 * v).collect()
                } else {
                    Vec::new()
                },
            ),
        };

    Ok(ProjectedNonmagneticPotential {
        z_atom: up.z_atom,
        e_fermi_ha,
        x_start: up.x_start,
        x_end: up.x_end,
        h_log: up.h_log,
        r_mt_bohr: up.r_mt_bohr,
        v_mtz_ha,
        r_bohr: up.r_bohr.clone(),
        r_times_v_ha,
        v_total_ha,
        rho_total_4pir2,
        n_rho2,
        rho2_present,
        rho_core_4pir2,
        audit: SpinProjectionAudit {
            source_sha256: stock.sha256.clone(),
            source_nspin: stock.nspin,
            sanitized_label_nul_bytes: stock.sanitized_label_nul_bytes,
            policy_applied: policy,
            max_abs_v_diff_ha,
            max_abs_rv_diff_ha_bohr,
            max_abs_rho_diff,
            zero_split,
            n_rho2,
            rho2_present,
        },
    })
}

/// Resample a projected nonmagnetic radial potential onto a target log mesh of `target_ndivin`
/// points ending at `target_r_ws_bohr`.
///
/// Interpolates the smooth product `r * V(r)` (never singular `V(r)`) via 4-point cubic
/// Lagrange interpolation in `x = ln(r)` to preserve the nuclear `-Z/r` cusp. Fails closed
/// under [`RadialResamplingPolicy::RejectRadiusDeficit`] when `stock_r_max_bohr < target_r_ws_bohr - tol_bohr`.
pub fn resample_log_radial_grid(
    projected: &ProjectedNonmagneticPotential,
    target_r_ws_bohr: f64,
    target_ndivin: usize,
    policy: RadialResamplingPolicy,
) -> Result<ResampledRadialPotential, DeckAdapterError> {
    if !target_r_ws_bohr.is_finite() || target_r_ws_bohr <= 0.0 {
        return Err(DeckAdapterError::InvalidPolicy(format!(
            "target_r_ws_bohr must be finite and > 0, got {target_r_ws_bohr}"
        )));
    }
    if target_ndivin < 4 {
        return Err(DeckAdapterError::InvalidPolicy(format!(
            "target_ndivin must be >= 4, got {target_ndivin}"
        )));
    }
    if projected.r_bohr.len() < 4 {
        return Err(DeckAdapterError::InvalidFormat(
            "source radial mesh must have >= 4 points for cubic resampling".into(),
        ));
    }

    let stock_r_max_bohr = projected.r_mt_bohr;
    let radius_deficit_bohr = (target_r_ws_bohr - stock_r_max_bohr).max(0.0);

    if let RadialResamplingPolicy::RejectRadiusDeficit { tol_bohr } = policy {
        if !tol_bohr.is_finite() || tol_bohr < 0.0 {
            return Err(DeckAdapterError::InvalidPolicy(format!(
                "tol_bohr must be finite and >= 0, got {tol_bohr}"
            )));
        }
        if stock_r_max_bohr < target_r_ws_bohr - tol_bohr {
            return Err(DeckAdapterError::RadiusDeficitRejected {
                stock_r_max_bohr,
                target_r_ws_bohr,
                tol_bohr,
            });
        }
    }

    let x_start = projected.x_start;
    let x_end = target_r_ws_bohr.ln();
    if x_end <= x_start {
        return Err(DeckAdapterError::InvalidPolicy(format!(
            "target_r_ws_bohr={target_r_ws_bohr} is <= source r_min={}",
            x_start.exp()
        )));
    }
    let h_log = (x_end - x_start) / ((target_ndivin - 1) as f64);

    let n_src = projected.r_bohr.len();
    if projected.rho2_present && projected.rho_core_4pir2.len() != n_src {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "source rho_core_4pir2 length {} does not match radial mesh length {n_src}",
            projected.rho_core_4pir2.len()
        )));
    }
    let x_src: Vec<f64> = (0..n_src)
        .map(|j| {
            if j + 1 == n_src {
                projected.x_end
            } else {
                projected.x_start + (j as f64) * projected.h_log
            }
        })
        .collect();
    let v_boundary = *projected.v_total_ha.last().expect("len >= 4");
    let rho_tot_boundary = *projected.rho_total_4pir2.last().expect("len >= 4");

    let mut r_bohr = Vec::with_capacity(target_ndivin);
    let mut r_times_v_ha = Vec::with_capacity(target_ndivin);
    let mut v_total_ha = Vec::with_capacity(target_ndivin);
    let mut n_total_r = Vec::with_capacity(target_ndivin);
    let mut n_core_r = if projected.rho2_present {
        Vec::with_capacity(target_ndivin)
    } else {
        Vec::new()
    };
    let mut extended_points = 0usize;

    let pot_stencil = if n_src >= 8 {
        8
    } else if n_src >= 6 {
        6
    } else {
        4
    };
    let rho_stencil = if n_src >= 6 { 6 } else { 4 };
    let interpolation_order = match pot_stencil {
        8 => "lagrange_8pt_in_ln_r_on_r_times_v",
        6 => "lagrange_6pt_in_ln_r_on_r_times_v",
        _ => "lagrange_4pt_in_ln_r_on_r_times_v",
    };

    for i in 0..target_ndivin {
        let x_q = if i + 1 == target_ndivin {
            x_end
        } else {
            x_start + (i as f64) * h_log
        };
        let r_q = if i + 1 == target_ndivin {
            target_r_ws_bohr
        } else {
            x_q.exp()
        };
        let inv_4pir2 = 1.0 / (4.0 * PI * r_q * r_q);

        if r_q > stock_r_max_bohr + 1e-12 {
            extended_points += 1;
            let v_q = v_boundary;
            r_bohr.push(r_q);
            v_total_ha.push(v_q);
            r_times_v_ha.push(r_q * v_q);
            n_total_r.push((rho_tot_boundary * inv_4pir2).max(0.0));
            if projected.rho2_present {
                n_core_r.push(0.0);
            }
        } else {
            let x_clamped = x_q.clamp(projected.x_start, projected.x_end);
            let rv_q =
                lagrange_on_log_grid(&x_src, &projected.r_times_v_ha, x_clamped, pot_stencil);
            let rho_tot_q =
                lagrange_on_log_grid(&x_src, &projected.rho_total_4pir2, x_clamped, rho_stencil)
                    .max(0.0);
            r_bohr.push(r_q);
            r_times_v_ha.push(rv_q);
            v_total_ha.push(rv_q / r_q);
            n_total_r.push(rho_tot_q * inv_4pir2);
            if projected.rho2_present {
                let rho_core_q =
                    lagrange_on_log_grid(&x_src, &projected.rho_core_4pir2, x_clamped, rho_stencil)
                        .max(0.0);
                n_core_r.push(rho_core_q * inv_4pir2);
            }
        }
    }

    let preserved_cusp_ha_bohr =
        (r_bohr[1] * r_times_v_ha[0] - r_bohr[0] * r_times_v_ha[1]) / (r_bohr[1] - r_bohr[0]);

    Ok(ResampledRadialPotential {
        z_atom: projected.z_atom,
        e_fermi_ha: projected.e_fermi_ha,
        v_mtz_ha: projected.v_mtz_ha,
        r_ws_bohr: target_r_ws_bohr,
        x_start,
        x_end,
        h_log,
        r_bohr,
        r_times_v_ha,
        v_total_ha,
        n_total_r,
        n_rho2: projected.n_rho2,
        rho2_present: projected.rho2_present,
        n_core_r,
        spin_audit: projected.audit.clone(),
        resampling_audit: RadialResamplingAudit {
            policy_applied: policy,
            source_n_points: n_src,
            target_n_points: target_ndivin,
            stock_r_max_bohr,
            target_r_ws_bohr,
            radius_deficit_bohr,
            extended_points,
            extrapolation_applied: extended_points > 0,
            interpolation_order,
            preserved_cusp_ha_bohr,
        },
    })
}

fn lagrange_on_log_grid(xs: &[f64], ys: &[f64], x_q: f64, k: usize) -> f64 {
    let n = xs.len();
    debug_assert!(n >= k && k >= 2 && xs.len() == ys.len());
    let pos = xs.partition_point(|&x| x < x_q);
    let i0 = pos.saturating_sub(k / 2).min(n - k);
    let mut acc = 0.0_f64;
    for a in 0..k {
        let xa = xs[i0 + a];
        let mut w = 1.0_f64;
        for b in 0..k {
            if a != b {
                w *= (x_q - xs[i0 + b]) / (xa - xs[i0 + b]);
            }
        }
        acc += ys[i0 + a] * w;
    }
    acc
}

// ============================================================================
// Clean-room deck preflight (`i_new` + `position.dat`)
// ============================================================================

/// Structured classification distinguishing native BAANDI executability from
/// unconfirmed upstream cross-code parity conventions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatibilityGapCategory {
    /// BAANDI cannot execute this physics natively (e.g., fully relativistic valence,
    /// full-potential, magnetic spin, unsupported XC/method/contour/k-scheme).
    NativeUnsupported,
    /// BAANDI provides an explicit opt-in knob, but the caller did not specify the
    /// required policy or variant (e.g., VWN5 vs VWN-RPA, split nspin=2 stock projection,
    /// stock radius deficit extension).
    PolicySelectionRequired,
    /// BAANDI can execute the requested physics natively behind opt-in flags, while
    /// upstream cross-code convention equivalence remains unconfirmed and therefore
    /// still fails closed for parity claims.
    UpstreamEquivalenceUnconfirmed,
}

/// Machine-readable compatibility gap identifier emitted by [`parse_kkr_deck_preflight`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CompatibilityGapCode {
    UnsupportedScfMethod,
    UnsupportedPotentialType,
    UnsupportedSpinMode,
    FullyRelativisticValenceUnsupported,
    UnsupportedCoreRelativity,
    UnsupportedXcFunctional,
    ExternalEmeshFileUnsupported,
    FiniteTemperatureContourUnsupported,
    UnsupportedKMeshScheme,
    UnsupportedKMeshSymmetry,
    VwnVariantAmbiguous,
    StockSpinChannelSplit,
    StockRadiusDeficit,
    ScalarRelativisticValenceUpstreamUnconfirmed,
    DiracCoreConfinementUpstreamUnconfirmed,
    CpaChargeCorrectionConventionUnconfirmed,
    SpecialKMeshShiftUnspecified,
    ContourQuadratureUnconfirmed,
    BroydenMixingUpstreamUnconfirmed,
}

impl CompatibilityGapCode {
    /// Canonical category for this gap code.
    pub const fn category(self) -> CompatibilityGapCategory {
        match self {
            Self::UnsupportedScfMethod
            | Self::UnsupportedPotentialType
            | Self::UnsupportedSpinMode
            | Self::FullyRelativisticValenceUnsupported
            | Self::UnsupportedCoreRelativity
            | Self::UnsupportedXcFunctional
            | Self::ExternalEmeshFileUnsupported
            | Self::FiniteTemperatureContourUnsupported
            | Self::UnsupportedKMeshScheme
            | Self::UnsupportedKMeshSymmetry => CompatibilityGapCategory::NativeUnsupported,

            Self::VwnVariantAmbiguous | Self::StockSpinChannelSplit | Self::StockRadiusDeficit => {
                CompatibilityGapCategory::PolicySelectionRequired
            }

            Self::ScalarRelativisticValenceUpstreamUnconfirmed
            | Self::DiracCoreConfinementUpstreamUnconfirmed
            | Self::CpaChargeCorrectionConventionUnconfirmed
            | Self::SpecialKMeshShiftUnspecified
            | Self::ContourQuadratureUnconfirmed
            | Self::BroydenMixingUpstreamUnconfirmed => {
                CompatibilityGapCategory::UpstreamEquivalenceUnconfirmed
            }
        }
    }
}

/// Structured blocking compatibility gap explaining why a deck cannot run silently
/// or claim confirmed upstream equivalence.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompatibilityGap {
    pub category: CompatibilityGapCategory,
    pub code: CompatibilityGapCode,
    pub detail: String,
}

impl CompatibilityGap {
    pub fn new(code: CompatibilityGapCode, detail: impl Into<String>) -> Self {
        Self {
            category: code.category(),
            code,
            detail: detail.into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DeckComponentSpec {
    pub label: String,
    pub concentration: f64,
    pub potential_file: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EnergyOriginContract {
    pub internal_energy_unit: &'static str,
    pub source_energy_unit: &'static str,
    pub reference: &'static str,
    pub erbot_ry: f64,
    pub erbot_ha: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct KMeshContract {
    pub scheme_code: isize,
    pub scheme_name: String,
    pub grid: [usize; 3],
    pub symmetrize_bz: isize,
    pub shift_explicit: Option<[f64; 3]>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ContourContract {
    pub read_emesh_file: bool,
    pub n_energy_points: usize,
    pub erbot_ha: f64,
    pub temperature_k: f64,
    pub quadrature_rule: &'static str,
    pub quadrature_explicit: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct RelativityContract {
    pub valence_code: usize,
    pub valence_mode: String,
    pub core_code: usize,
    pub core_mode: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct XcContract {
    pub raw_spec: String,
    pub normalized: String,
    pub vwn_variant_unspecified: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ElectrostaticsContract {
    pub potential_type_code: usize,
    pub potential_type_name: String,
    pub cpa_charge_correction_enabled: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MixingContract {
    pub scf_max_iterations: usize,
    pub scf_mixing_algorithm: usize,
    pub scf_mixing_quantity: usize,
    pub scf_mixing_alpha: f64,
    pub energy_tol_ha: f64,
    pub potential_tol_ha: f64,
    pub cpa_max_iterations: usize,
    pub cpa_mixing_scheme: usize,
    pub cpa_mixing_alpha_standard: f64,
    pub cpa_mixing_alpha_conservative: f64,
    pub cpa_e_switch_ha: f64,
    pub cpa_t_matrix_tol: f64,
}

/// Complete structured preflight audit for an `i_new` + `position.dat` KKR deck.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct DeckCompatibilityPreflight {
    pub deck_sha256: String,
    pub position_sha256: String,
    pub system_id: String,
    /// True iff zero `NativeUnsupported` and zero unresolved `PolicySelectionRequired` gaps remain.
    pub native_executable: bool,
    /// True iff zero `NativeUnsupported`, zero `PolicySelectionRequired`, and zero
    /// `UpstreamEquivalenceUnconfirmed` gaps remain.
    pub upstream_equivalence_confirmed: bool,
    /// Strictly `native_executable && upstream_equivalence_confirmed` (fail-closed parity gate).
    pub compatible: bool,
    pub method_code: isize,
    pub method_name: String,
    pub spin_index: usize,
    pub spin_mode: String,
    pub lmax: usize,
    pub ndivin: usize,
    pub lattice_a_bohr: f64,
    pub bravais_rows_bohr: [[f64; 3]; 3],
    pub cell_volume_bohr3: f64,
    pub r_ws_bohr: f64,
    pub components: Vec<DeckComponentSpec>,
    pub energy_origin: EnergyOriginContract,
    pub k_mesh: KMeshContract,
    pub contour: ContourContract,
    pub relativity: RelativityContract,
    pub xc: XcContract,
    pub electrostatics: ElectrostaticsContract,
    pub mixing: MixingContract,
    pub blocking_gaps: Vec<CompatibilityGap>,
    pub native_blocking_gaps: Vec<CompatibilityGap>,
    pub upstream_equivalence_gaps: Vec<CompatibilityGap>,
}

impl DeckCompatibilityPreflight {
    /// Recompute `native_blocking_gaps`, `upstream_equivalence_gaps`, `native_executable`,
    /// `upstream_equivalence_confirmed`, and `compatible` from `blocking_gaps`.
    pub fn recompute_status(&mut self) {
        self.native_blocking_gaps = self
            .blocking_gaps
            .iter()
            .filter(|g| {
                matches!(
                    g.category,
                    CompatibilityGapCategory::NativeUnsupported
                        | CompatibilityGapCategory::PolicySelectionRequired
                )
            })
            .cloned()
            .collect();
        self.upstream_equivalence_gaps = self
            .blocking_gaps
            .iter()
            .filter(|g| g.category == CompatibilityGapCategory::UpstreamEquivalenceUnconfirmed)
            .cloned()
            .collect();
        self.native_executable = self.native_blocking_gaps.is_empty();
        self.upstream_equivalence_confirmed =
            self.native_executable && self.upstream_equivalence_gaps.is_empty();
        self.compatible = self.native_executable && self.upstream_equivalence_confirmed;
    }

    /// True iff zero `NativeUnsupported` and zero `PolicySelectionRequired` gaps remain.
    pub fn is_native_executable(&self) -> bool {
        self.native_executable
    }

    /// True iff zero blocking compatibility gaps of any category remain
    /// (`native_executable && upstream_equivalence_confirmed`).
    pub fn is_supported(&self) -> bool {
        self.compatible
    }

    /// Fail closed with [`DeckAdapterError::UnsupportedDeck`] if ANY compatibility gap exists.
    pub fn require_supported(&self) -> Result<(), DeckAdapterError> {
        if self.blocking_gaps.is_empty() {
            Ok(())
        } else {
            Err(DeckAdapterError::UnsupportedDeck(
                self.blocking_gaps.clone(),
            ))
        }
    }

    /// Audit parsed stock potential files against this deck's nonmagnetic spin requirement
    /// and ASA `r_ws_bohr`, appending explicit blocking gaps (never silently bypassing!).
    pub fn audit_stock_potentials(
        &mut self,
        stocks: &[(&str, &StockMtPotential)],
        spin_policy: StockSpinProjectionPolicy,
        resampling_policy: RadialResamplingPolicy,
    ) -> Result<Vec<ResampledRadialPotential>, DeckAdapterError> {
        let mut results = Vec::with_capacity(stocks.len());
        for &(label, stock) in stocks {
            let projected = match project_stock_potential_nonmagnetic(stock, spin_policy) {
                Ok(p) => p,
                Err(DeckAdapterError::SplitSpinChannelRejected {
                    max_abs_v_diff_ha,
                    max_abs_rv_diff_ha_bohr,
                    split_tol_ha,
                }) => {
                    self.blocking_gaps.push(CompatibilityGap::new(
                        CompatibilityGapCode::StockSpinChannelSplit,
                        format!(
                            "component '{label}' stock potential has split nspin=2 channels (max|V_up-V_dn|={max_abs_v_diff_ha:.6e} Ha, max|r*(V_up-V_dn)|={max_abs_rv_diff_ha_bohr:.6e} Ha*Bohr > tol={split_tol_ha:.3e} Ha)"
                        ),
                    ));
                    self.recompute_status();
                    return Err(DeckAdapterError::SplitSpinChannelRejected {
                        max_abs_v_diff_ha,
                        max_abs_rv_diff_ha_bohr,
                        split_tol_ha,
                    });
                }
                Err(e) => return Err(e),
            };
            let target_ndivin = self.ndivin.max(4);
            let resampled = match resample_log_radial_grid(
                &projected,
                self.r_ws_bohr,
                target_ndivin,
                resampling_policy,
            ) {
                Ok(r) => r,
                Err(DeckAdapterError::RadiusDeficitRejected {
                    stock_r_max_bohr,
                    target_r_ws_bohr,
                    tol_bohr,
                }) => {
                    self.blocking_gaps.push(CompatibilityGap::new(
                        CompatibilityGapCode::StockRadiusDeficit,
                        format!(
                            "component '{label}' stock r_max={stock_r_max_bohr:.6} Bohr < alloy R_WS={target_r_ws_bohr:.6} Bohr (tol={tol_bohr:.3e})"
                        ),
                    ));
                    self.recompute_status();
                    return Err(DeckAdapterError::RadiusDeficitRejected {
                        stock_r_max_bohr,
                        target_r_ws_bohr,
                        tol_bohr,
                    });
                }
                Err(e) => return Err(e),
            };
            results.push(resampled);
        }
        self.recompute_status();
        Ok(results)
    }
}

/// Clean-room preflight parser for `i_new` + `position.dat` text inputs.
pub fn parse_kkr_deck_preflight(
    i_new_text: &str,
    position_text: &str,
) -> Result<DeckCompatibilityPreflight, DeckAdapterError> {
    let deck_sha256 = sha256_hex(i_new_text.as_bytes());
    let position_sha256 = sha256_hex(position_text.as_bytes());

    let kv = parse_colon_kv_map(i_new_text);
    let pos = parse_position_dat(position_text)?;

    let cell = Cell::from_user_rows_bohr(pos.bravais_rows_bohr)
        .map_err(|e| DeckAdapterError::InvalidFormat(format!("invalid position.dat cell: {e}")))?;
    let cell_volume_bohr3 = cell.volume_bohr3();
    let r_ws_bohr = (3.0 * cell_volume_bohr3 / (4.0 * PI)).cbrt();

    let pot_files: Vec<String> = get_opt_str(&kv, "default potential input file name")
        .map(|s| {
            s.split(',')
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let components: Vec<DeckComponentSpec> = pos
        .components
        .into_iter()
        .enumerate()
        .map(|(idx, (label, concentration))| DeckComponentSpec {
            label,
            concentration,
            potential_file: pot_files.get(idx).cloned(),
        })
        .collect();

    let system_id = get_opt_str(&kv, "text identification")
        .unwrap_or("unnamed")
        .to_string();
    let method_code = get_req_isize(&kv, "method of scf calculation")?;
    let potential_type_code = get_req_usize(&kv, "potential type")?;
    let spin_index = get_req_usize(&kv, "spin index param")?;
    let val_rel_code = get_req_usize(&kv, "val. electron rel")?;
    let core_rel_code = get_req_usize(&kv, "core electron rel")?;
    let xc_raw = get_req_str(&kv, "exch-corr. lda type")?.to_string();
    let lmax = get_req_usize(&kv, "default lmax-t matrix")?;
    let ndivin = get_opt_usize(&kv, "default no. rad points ndivin")?.unwrap_or(0);

    let read_emesh_code = get_opt_usize(&kv, "read e-mesh from emeshs.inp")?.unwrap_or(0);
    let n_energy_points = get_req_usize(&kv, "no. energy grids")?;
    let erbot_ry = get_req_f64(&kv, "real axis bottom, erbot")?;
    let erbot_ha = ry_to_ha(erbot_ry);
    let temperature_k = get_opt_f64(&kv, "temperature parameter")?.unwrap_or(0.0);

    let k_scheme_code = get_req_isize(&kv, "scheme to generate k")?;
    let k_grid_str = get_req_str(&kv, "kx, ky, kz division")?;
    let k_grid_vals: Vec<usize> = k_grid_str
        .split_whitespace()
        .map(|t| {
            t.parse::<usize>().map_err(|_| {
                DeckAdapterError::InvalidFormat(format!("invalid k-grid integer '{t}'"))
            })
        })
        .collect::<Result<_, _>>()?;
    if k_grid_vals.len() != 3 || k_grid_vals.contains(&0) {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "Kx, Ky, Kz Division must specify 3 positive integers, got '{k_grid_str}'"
        )));
    }
    let k_grid = [k_grid_vals[0], k_grid_vals[1], k_grid_vals[2]];
    let symmetrize_bz = get_opt_isize(&kv, "symmetrize bz integration")?.unwrap_or(0);
    let cpa_charge_corr =
        get_opt_usize(&kv, "include cpa/sro charge correction")?.unwrap_or(0) != 0;

    // Optional explicit k-mesh shift override key if a deck declares one explicitly.
    let shift_explicit = match get_opt_str(&kv, "explicit k-mesh shift") {
        Some(s) => {
            let vals: Vec<f64> = s
                .split_whitespace()
                .map(|t| parse_fortran_f64(t, 0, "explicit k-mesh shift"))
                .collect::<Result<_, _>>()?;
            if vals.len() != 3 {
                return Err(DeckAdapterError::InvalidFormat(format!(
                    "explicit k-mesh shift must have 3 floats, got '{s}'"
                )));
            }
            Some([vals[0], vals[1], vals[2]])
        }
        None => None,
    };

    // Optional explicit contour quadrature confirmation key.
    let quadrature_explicit =
        get_opt_str(&kv, "explicit contour quadrature").map(|s| s.trim().to_ascii_lowercase());

    let scf_max_iterations = get_opt_usize(&kv, "no. iterations")?.unwrap_or(100);
    let scf_mixing_algorithm = get_opt_usize(&kv, "mixing algorithm")?.unwrap_or(0);
    let scf_mixing_quantity = get_opt_usize(&kv, "mixing quantity type")?.unwrap_or(1);
    let scf_mixing_alpha = get_opt_f64(&kv, "default mixing parameter")?.unwrap_or(0.05);
    let energy_tol_ha = ry_to_ha(get_opt_f64(&kv, "energy (ryd) tol")?.unwrap_or(1e-5));
    let potential_tol_ha = ry_to_ha(get_opt_f64(&kv, "potential tol")?.unwrap_or(1e-6));

    let cpa_max_iterations =
        get_opt_usize(&kv, "maximum effective medium iterations")?.unwrap_or(200);
    let cpa_mixing_scheme = get_opt_usize(&kv, "effective medium mixing scheme")?.unwrap_or(0);
    let (cpa_alpha_std, cpa_alpha_cons) =
        match get_opt_str(&kv, "effective medium mixing parameters") {
            Some(s) => {
                let vals = parse_fortran_floats_from_line(s, 0)?;
                match vals.as_slice() {
                    [a] => (*a, *a),
                    [a, b, ..] => (*a, *b),
                    [] => (0.5, 0.5),
                }
            }
            None => (0.5, 0.5),
        };
    let cpa_e_switch_ha =
        ry_to_ha(get_opt_f64(&kv, "effective medium mixing eswitch value")?.unwrap_or(0.0));
    let cpa_t_matrix_tol = get_opt_f64(&kv, "effective medium t-matrix tol")?.unwrap_or(1e-7);

    let mut blocking_gaps = Vec::new();

    // 1. Method
    let method_name = match method_code {
        2 => "kkr",
        3 => "kkr_cpa",
        1 => "lsms",
        5 => "kkr_cpa_sro",
        _ => "other",
    }
    .to_string();
    if method_code != 2 && method_code != 3 {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::UnsupportedScfMethod,
            format!(
                "Method of SCF Calculation = {method_code} ({method_name}) is unsupported; only KKR (2) and KKR-CPA (3) are in scope"
            ),
        ));
    }

    // 2. Potential type
    let potential_type_name = match potential_type_code {
        0 => "muffin_tin",
        1 => "asa",
        2 => "muffin_tin_asa",
        3 => "full_potential",
        _ => "other",
    }
    .to_string();
    if potential_type_code != 0 && potential_type_code != 1 {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::UnsupportedPotentialType,
            format!(
                "Potential Type = {potential_type_code} ({potential_type_name}) is unsupported; only spherical MT (0) and ASA (1) are in scope"
            ),
        ));
    }

    // 3. Spin mode
    let spin_mode = match spin_index {
        1 => "nonmagnetic",
        2 => "collinear",
        3 => "noncollinear",
        _ => "unknown",
    }
    .to_string();
    if spin_index != 1 {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::UnsupportedSpinMode,
            format!(
                "Spin Index Param = {spin_index} ({spin_mode}) is unsupported; only nonmagnetic (1) is implemented"
            ),
        ));
    }

    // 4. Relativity (valence + core)
    let valence_mode = match val_rel_code {
        0 => "non_relativistic",
        1 => "scalar_relativistic",
        2 => "fully_relativistic",
        _ => "unknown",
    }
    .to_string();
    match val_rel_code {
        0 => {}
        1 => blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::ScalarRelativisticValenceUpstreamUnconfirmed,
            "Val. Electron Rel = 1 is natively executable via kkr.valence_relativity = \"scalar_relativistic\" (Koelling-Harmon), but upstream cross-code scalar-relativistic radial/t-matrix conventions remain unconfirmed",
        )),
        _ => blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::FullyRelativisticValenceUnsupported,
            format!("Val. Electron Rel = {val_rel_code} ({valence_mode}) is unsupported"),
        )),
    }

    let core_mode = match core_rel_code {
        0 => "non_relativistic",
        1 => "fully_relativistic_dirac",
        _ => "unknown",
    }
    .to_string();
    match core_rel_code {
        0 => {}
        1 => blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::DiracCoreConfinementUpstreamUnconfirmed,
            "Core Electron Rel = 1 is natively executable via scf.core_mode = \"dirac_live\" (with explicit component core_shells), but upstream finite-sphere Dirac core confinement and semi-core conventions remain unconfirmed",
        )),
        _ => blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::UnsupportedCoreRelativity,
            format!("Core Electron Rel = {core_rel_code} ({core_mode}) is unsupported"),
        )),
    }

    // 5. Exchange-Correlation (NEVER silently guess VWN5 vs VWN-RPA for Type = 1!)
    let xc_trimmed = xc_raw.trim();
    let (xc_normalized, vwn_variant_unspecified) = match xc_trimmed.to_ascii_lowercase().as_str() {
        "1" | "vwn" | "lda_vwn" => {
            blocking_gaps.push(CompatibilityGap::new(
                CompatibilityGapCode::VwnVariantAmbiguous,
                "Exch-Corr. LDA Type = 1 (VWN) does not distinguish VWN5 vs VWN-RPA; select an explicit variant (--vwn-variant vwn5|vwn_rpa)",
            ));
            ("vwn_variant_unspecified".to_string(), true)
        }
        "2" | "pz" | "lda_pz" | "lda_pz81" => ("lda_pz81".to_string(), false),
        "lda_vwn5" | "vwn5" => ("lda_vwn5".to_string(), false),
        "lda_vwn_rpa" | "vwn_rpa" => ("lda_vwn_rpa".to_string(), false),
        other => {
            blocking_gaps.push(CompatibilityGap::new(
                CompatibilityGapCode::UnsupportedXcFunctional,
                format!("Exch-Corr. LDA Type = '{xc_trimmed}' ({other}) is unsupported"),
            ));
            (format!("unsupported:{other}"), false)
        }
    };

    // 6. CPA charge-transfer electrostatics
    if cpa_charge_corr {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::CpaChargeCorrectionConventionUnconfirmed,
            "Include CPA/SRO Charge Correction = 1 is natively executable via [scf.electrostatics] with an explicit screening parameter beta_scr, but upstream ASA CPA screened Madelung convention and beta_scr definition remain unconfirmed",
        ));
    }

    // 7. Contour & temperature
    let read_emesh_file = read_emesh_code != 0;
    if read_emesh_file {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::ExternalEmeshFileUnsupported,
            "Read E-mesh from emeshs.inp = 1 is not supported by inline contour contract",
        ));
    }
    if temperature_k < 0.0 || !temperature_k.is_finite() {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "invalid Temperature Parameter = {temperature_k}"
        )));
    }
    if temperature_k > 0.0 {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::FiniteTemperatureContourUnsupported,
            format!(
                "Temperature Parameter = {temperature_k} K requires Matsubara finite-T contour (only T = 0 K semicircular contour is supported)"
            ),
        ));
    } else if !read_emesh_file {
        let confirmed = matches!(
            quadrature_explicit.as_deref(),
            Some("semicircle_gauss_legendre" | "semicircle_gauss_legendre_upper_half_plane")
        );
        if !confirmed {
            blocking_gaps.push(CompatibilityGap::new(
                CompatibilityGapCode::ContourQuadratureUnconfirmed,
                "T = 0 K complex energy contour is natively executable via BAANDI's semicircle Gauss-Legendre quadrature, but upstream contour node/weight placement is unspecified; declare 'Explicit Contour Quadrature :: semicircle_gauss_legendre' to confirm equivalence",
            ));
        }
    }

    // 8. k-mesh scheme & shift convention
    let k_scheme_name = match k_scheme_code {
        0 => "special_kpoints",
        1 => "tetrahedron",
        2 => "direction",
        _ => "unknown",
    }
    .to_string();
    if k_scheme_code != 0 {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::UnsupportedKMeshScheme,
            format!(
                "Scheme to Generate K = {k_scheme_code} ({k_scheme_name}) is unsupported; only Scheme = 0 (Special K-points) is in scope"
            ),
        ));
    } else if shift_explicit.is_none() {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::SpecialKMeshShiftUnspecified,
            "Scheme = 0 (Special K-points) is natively executable via [k_mesh], but Gamma-centered [0,0,0] vs shifted [0.5,0.5,0.5] grid convention is unspecified; declare 'Explicit K-mesh Shift' to confirm upstream equivalence",
        ));
    }
    if symmetrize_bz != 0 && symmetrize_bz != 1 {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::UnsupportedKMeshSymmetry,
            format!("Symmetrize BZ Integration = {symmetrize_bz} is unsupported"),
        ));
    }

    // 9. Mixing scheme (linear/Anderson damped mixing executes natively; Broyden + eSwitch upstream equivalence unconfirmed)
    if scf_mixing_algorithm == 2 || cpa_mixing_scheme == 2 || cpa_e_switch_ha > 0.0 {
        blocking_gaps.push(CompatibilityGap::new(
            CompatibilityGapCode::BroydenMixingUpstreamUnconfirmed,
            format!(
                "Deck requests Broyden/eSwitch mixing (scf_mixing_algorithm={scf_mixing_algorithm}, cpa_mixing_scheme={cpa_mixing_scheme}, cpa_e_switch_ha={cpa_e_switch_ha:.4e} Ha); BAANDI executes natively with linear/Anderson damped mixing, while upstream Broyden+eSwitch equivalence remains unconfirmed"
            ),
        ));
    }

    let mut preflight = DeckCompatibilityPreflight {
        deck_sha256,
        position_sha256,
        system_id,
        native_executable: false,
        upstream_equivalence_confirmed: false,
        compatible: false,
        method_code,
        method_name,
        spin_index,
        spin_mode,
        lmax,
        ndivin,
        lattice_a_bohr: pos.a_bohr,
        bravais_rows_bohr: pos.bravais_rows_bohr,
        cell_volume_bohr3,
        r_ws_bohr,
        components,
        energy_origin: EnergyOriginContract {
            internal_energy_unit: "hartree",
            source_energy_unit: "rydberg",
            reference: "muffin_tin_zero_v_mtz",
            erbot_ry,
            erbot_ha,
        },
        k_mesh: KMeshContract {
            scheme_code: k_scheme_code,
            scheme_name: k_scheme_name,
            grid: k_grid,
            symmetrize_bz,
            shift_explicit,
        },
        contour: ContourContract {
            read_emesh_file,
            n_energy_points,
            erbot_ha,
            temperature_k,
            quadrature_rule: "semicircle_gauss_legendre_upper_half_plane",
            quadrature_explicit,
        },
        relativity: RelativityContract {
            valence_code: val_rel_code,
            valence_mode,
            core_code: core_rel_code,
            core_mode,
        },
        xc: XcContract {
            raw_spec: xc_raw,
            normalized: xc_normalized,
            vwn_variant_unspecified,
        },
        electrostatics: ElectrostaticsContract {
            potential_type_code,
            potential_type_name,
            cpa_charge_correction_enabled: cpa_charge_corr,
        },
        mixing: MixingContract {
            scf_max_iterations,
            scf_mixing_algorithm,
            scf_mixing_quantity,
            scf_mixing_alpha,
            energy_tol_ha,
            potential_tol_ha,
            cpa_max_iterations,
            cpa_mixing_scheme,
            cpa_mixing_alpha_standard: cpa_alpha_std,
            cpa_mixing_alpha_conservative: cpa_alpha_cons,
            cpa_e_switch_ha,
            cpa_t_matrix_tol,
        },
        blocking_gaps,
        native_blocking_gaps: Vec::new(),
        upstream_equivalence_gaps: Vec::new(),
    };
    preflight.recompute_status();
    Ok(preflight)
}

/// Convenience file loader for [`parse_kkr_deck_preflight`].
pub fn parse_kkr_deck_preflight_files(
    i_new_path: &Path,
    position_path: &Path,
) -> Result<DeckCompatibilityPreflight, DeckAdapterError> {
    let i_new = fs::read_to_string(i_new_path).map_err(|e| {
        DeckAdapterError::Io(format!("failed to read '{}': {e}", i_new_path.display()))
    })?;
    let pos = fs::read_to_string(position_path).map_err(|e| {
        DeckAdapterError::Io(format!("failed to read '{}': {e}", position_path.display()))
    })?;
    parse_kkr_deck_preflight(&i_new, &pos)
}

// ============================================================================
// Internal parsers & strict NUL hygiene helpers
// ============================================================================

fn read_clean_line(
    lines: &[&[u8]],
    cursor: &mut usize,
    context: &str,
) -> Result<String, DeckAdapterError> {
    if *cursor >= lines.len() {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "unexpected EOF while reading {context}"
        )));
    }
    let line_no = *cursor + 1;
    let raw = lines[*cursor];
    *cursor += 1;
    if raw.contains(&0u8) {
        return Err(DeckAdapterError::EmbeddedNulInNumericData { line: line_no });
    }
    String::from_utf8(raw.to_vec()).map_err(|e| {
        DeckAdapterError::InvalidFormat(format!("line {line_no} ({context}) invalid UTF-8: {e}"))
    })
}

fn read_fortran_float_block(
    lines: &[&[u8]],
    cursor: &mut usize,
    count: usize,
    context: &str,
) -> Result<Vec<f64>, DeckAdapterError> {
    let mut values = Vec::with_capacity(count);
    while values.len() < count {
        let line = read_clean_line(lines, cursor, context)?;
        let parsed = parse_fortran_floats_from_line(&line, *cursor)?;
        if parsed.is_empty() {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {}: empty numeric line while reading {context} ({}/{count})",
                *cursor,
                values.len()
            )));
        }
        values.extend(parsed);
    }
    if values.len() != count {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "line {}: expected exactly {count} floats in {context}, got {}",
            *cursor,
            values.len()
        )));
    }
    Ok(values)
}

fn read_core_state_line(
    lines: &[&[u8]],
    cursor: &mut usize,
) -> Result<(StockCoreState, usize), DeckAdapterError> {
    if *cursor >= lines.len() {
        return Err(DeckAdapterError::InvalidFormat(
            "unexpected EOF while reading core-state descriptor line".into(),
        ));
    }
    let line_no = *cursor + 1;
    let raw = lines[*cursor];
    *cursor += 1;

    // Scan the first 4 whitespace-separated numeric tokens directly over raw bytes.
    // Any \x00 byte inside or before those 4 numeric tokens fails closed!
    let mut i = 0usize;
    let mut spans = [(0usize, 0usize); 4];
    for span in &mut spans {
        while i < raw.len() && raw[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= raw.len() {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {line_no}: core-state line has fewer than 4 numeric fields"
            )));
        }
        if raw[i] == 0u8 {
            return Err(DeckAdapterError::EmbeddedNulInNumericData { line: line_no });
        }
        let start = i;
        while i < raw.len() && !raw[i].is_ascii_whitespace() {
            if raw[i] == 0u8 {
                return Err(DeckAdapterError::EmbeddedNulInNumericData { line: line_no });
            }
            i += 1;
        }
        *span = (start, i);
    }

    let tok = |idx: usize| -> Result<&str, DeckAdapterError> {
        let (s, e) = spans[idx];
        std::str::from_utf8(&raw[s..e]).map_err(|err| {
            DeckAdapterError::InvalidFormat(format!("line {line_no}: invalid UTF-8 token: {err}"))
        })
    };

    let n: usize = tok(0)?
        .parse()
        .map_err(|_| DeckAdapterError::InvalidFormat(format!("line {line_no}: invalid core n")))?;
    let l: usize = tok(1)?
        .parse()
        .map_err(|_| DeckAdapterError::InvalidFormat(format!("line {line_no}: invalid core l")))?;
    let kappa: isize = tok(2)?.parse().map_err(|_| {
        DeckAdapterError::InvalidFormat(format!("line {line_no}: invalid core kappa"))
    })?;
    let eig_ry = parse_fortran_f64(tok(3)?, line_no, "core eigenvalue")?;

    // Inspect remaining label suffix: ONLY trailing \x00 bytes are permitted here.
    let suffix = &raw[i..];
    let nul_count = suffix.iter().filter(|&&b| b == 0u8).count();
    let cleaned_bytes: Vec<u8> = suffix.iter().copied().filter(|&b| b != 0u8).collect();
    let label = String::from_utf8(cleaned_bytes)
        .map_err(|e| {
            DeckAdapterError::InvalidFormat(format!(
                "line {line_no}: core-state label invalid UTF-8: {e}"
            ))
        })?
        .trim()
        .to_string();

    Ok((
        StockCoreState {
            n,
            l,
            kappa,
            eigenvalue_ha: ry_to_ha(eig_ry),
            label,
        },
        nul_count,
    ))
}

fn parse_fortran_f64(token: &str, line: usize, name: &str) -> Result<f64, DeckAdapterError> {
    let normalized = token.trim().replace(['D', 'd'], "E");
    let v: f64 = normalized.parse().map_err(|_| {
        DeckAdapterError::InvalidFormat(format!("line {line}: invalid float for {name}: '{token}'"))
    })?;
    if !v.is_finite() {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "line {line}: non-finite float for {name}: '{token}'"
        )));
    }
    Ok(v)
}

/// Scan Fortran scientific/decimal floats from a line, handling glued negative fixed-width
/// fields such as `-0.4799756860563E+02-0.4799750959461E+02` without spaces.
fn parse_fortran_floats_from_line(
    line: &str,
    line_no: usize,
) -> Result<Vec<f64>, DeckAdapterError> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        if bytes[i] == b'+' || bytes[i] == b'-' {
            i += 1;
        }
        let mut has_digits = false;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            has_digits = true;
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                has_digits = true;
                i += 1;
            }
        }
        if !has_digits {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "line {line_no}: unexpected token near '{}'",
                &line[start..]
            )));
        }
        if i < bytes.len() && matches!(bytes[i], b'E' | b'e' | b'D' | b'd') {
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            let exp_start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i == exp_start {
                return Err(DeckAdapterError::InvalidFormat(format!(
                    "line {line_no}: malformed exponent in '{}'",
                    &line[start..i]
                )));
            }
        }
        let tok = &line[start..i];
        out.push(parse_fortran_f64(tok, line_no, "float")?);
    }
    Ok(out)
}

fn parse_colon_kv_map(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty()
            || line.starts_with('#')
            || line.starts_with('=')
            || line.starts_with('*')
        {
            continue;
        }
        if let Some((k, v)) = line.split_once("::") {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if !key.is_empty() {
                out.push((key, val));
            }
        }
    }
    out
}

fn get_opt_str<'a>(kv: &'a [(String, String)], prefix: &str) -> Option<&'a str> {
    let p = prefix.to_ascii_lowercase();
    kv.iter()
        .find(|(k, _)| k == &p || k.starts_with(&p))
        .map(|(_, v)| v.as_str())
}

fn get_req_str<'a>(kv: &'a [(String, String)], prefix: &str) -> Result<&'a str, DeckAdapterError> {
    get_opt_str(kv, prefix).ok_or_else(|| {
        DeckAdapterError::InvalidFormat(format!("missing required deck key '{prefix}'"))
    })
}

fn get_opt_usize(kv: &[(String, String)], prefix: &str) -> Result<Option<usize>, DeckAdapterError> {
    match get_opt_str(kv, prefix) {
        Some(v) => v.parse::<usize>().map(Some).map_err(|_| {
            DeckAdapterError::InvalidFormat(format!("invalid integer for '{prefix}': '{v}'"))
        }),
        None => Ok(None),
    }
}

fn get_req_usize(kv: &[(String, String)], prefix: &str) -> Result<usize, DeckAdapterError> {
    let v = get_req_str(kv, prefix)?;
    v.parse::<usize>().map_err(|_| {
        DeckAdapterError::InvalidFormat(format!("invalid integer for '{prefix}': '{v}'"))
    })
}

fn get_opt_isize(kv: &[(String, String)], prefix: &str) -> Result<Option<isize>, DeckAdapterError> {
    match get_opt_str(kv, prefix) {
        Some(v) => v.parse::<isize>().map(Some).map_err(|_| {
            DeckAdapterError::InvalidFormat(format!("invalid signed integer for '{prefix}': '{v}'"))
        }),
        None => Ok(None),
    }
}

fn get_req_isize(kv: &[(String, String)], prefix: &str) -> Result<isize, DeckAdapterError> {
    let v = get_req_str(kv, prefix)?;
    v.parse::<isize>().map_err(|_| {
        DeckAdapterError::InvalidFormat(format!("invalid signed integer for '{prefix}': '{v}'"))
    })
}

fn get_opt_f64(kv: &[(String, String)], prefix: &str) -> Result<Option<f64>, DeckAdapterError> {
    match get_opt_str(kv, prefix) {
        Some(v) => parse_fortran_f64(v, 0, prefix).map(Some),
        None => Ok(None),
    }
}

fn get_req_f64(kv: &[(String, String)], prefix: &str) -> Result<f64, DeckAdapterError> {
    let v = get_req_str(kv, prefix)?;
    parse_fortran_f64(v, 0, prefix)
}

struct ParsedPositionDat {
    a_bohr: f64,
    bravais_rows_bohr: [[f64; 3]; 3],
    components: Vec<(String, f64)>,
}

fn parse_position_dat(text: &str) -> Result<ParsedPositionDat, DeckAdapterError> {
    let data_lines: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim()))
        .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'))
        .collect();

    if data_lines.len() < 5 {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "position.dat requires at least 5 non-comment lines (a, 3 Bravais rows, >= 1 site), got {}",
            data_lines.len()
        )));
    }

    let a_bohr = parse_fortran_f64(data_lines[0].1, data_lines[0].0, "lattice a_bohr")?;
    if a_bohr <= 0.0 {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "position.dat lattice constant a_bohr must be > 0, got {a_bohr}"
        )));
    }

    let mut bravais_rows_bohr = [[0.0_f64; 3]; 3];
    for row_idx in 0..3 {
        let (ln, row_str) = data_lines[1 + row_idx];
        let vals = parse_fortran_floats_from_line(row_str, ln)?;
        if vals.len() != 3 {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "position.dat line {ln}: expected 3 Bravais components, got {}",
                vals.len()
            )));
        }
        for col in 0..3 {
            bravais_rows_bohr[row_idx][col] = a_bohr * vals[col];
        }
    }

    // Site line: either `CPA x y z Elem1 c1 Elem2 c2 ...` or `Elem x y z`
    let (site_ln, site_str) = data_lines[4];
    let toks: Vec<&str> = site_str.split_whitespace().collect();
    let mut components = Vec::new();
    if toks.first().is_some_and(|t| t.eq_ignore_ascii_case("CPA")) {
        if toks.len() < 6 || !(toks.len() - 4).is_multiple_of(2) {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "position.dat line {site_ln}: malformed CPA site line '{site_str}'"
            )));
        }
        // Validate site coordinates are finite floats.
        for &coord in &toks[1..4] {
            let _ = parse_fortran_f64(coord, site_ln, "site coordinate")?;
        }
        let mut c_sum = 0.0_f64;
        for pair in toks[4..].as_chunks::<2>().0 {
            let label = pair[0].to_string();
            let conc = parse_fortran_f64(pair[1], site_ln, "CPA concentration")?;
            if conc <= 0.0 || conc > 1.0 {
                return Err(DeckAdapterError::InvalidFormat(format!(
                    "position.dat line {site_ln}: component '{label}' concentration must be in (0, 1], got {conc}"
                )));
            }
            c_sum += conc;
            components.push((label, conc));
        }
        if (c_sum - 1.0).abs() > CONCENTRATION_SUM_TOL {
            return Err(DeckAdapterError::InvalidFormat(format!(
                "position.dat line {site_ln}: CPA concentrations must sum to 1.0 within {CONCENTRATION_SUM_TOL:.1e}, got {c_sum:.15}"
            )));
        }
    } else if toks.len() >= 4 {
        for &coord in &toks[1..4] {
            let _ = parse_fortran_f64(coord, site_ln, "site coordinate")?;
        }
        components.push((toks[0].to_string(), 1.0));
    } else {
        return Err(DeckAdapterError::InvalidFormat(format!(
            "position.dat line {site_ln}: malformed site line '{site_str}'"
        )));
    }

    Ok(ParsedPositionDat {
        a_bohr,
        bravais_rows_bohr,
        components,
    })
}
